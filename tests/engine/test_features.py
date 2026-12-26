"""CPU-only RGB, renderer and rank fixtures. No live models, sockets or devices."""

import asyncio
from dataclasses import dataclass, replace
import multiprocessing
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from inference.api import RGB
from inference.models import Model
from inference.models.base import Prompt
from inference.vllm_backend.feature_refs import RankImages
from inference.vllm_backend.multimodal import render

from . import test_public_session as live
from .test_scheduler import FakeScheduler, Position, Request


@dataclass
class Feature:
    mm_hash: str
    data: object


class ProcessorOnly:
    pass


def rgb(seq, w=256, h=256):
    return RGB(seq, w, h, bytes([seq]) * (3 * w * h))


def prompt(pad, frames, reuse=0):
    ids = [1, 2, 3]
    for frame in frames:
        ids.extend([101, pad, 102, frame.seq + 200])
    return Prompt(tuple(ids), tuple(frames), reuse)


class Renderer:
    def __init__(self, pad):
        self.pad = pad
        self.stride = 32
        self.seen = []
        self.bad_layout = self.swap = self.omit = False

    async def __call__(self, prompts, *, skip_mm_cache):
        raw, = prompts
        keys = raw["multi_modal_uuids"]["image"]
        sizes = raw["multi_modal_data"]["image"]
        self.seen.append((tuple(sizes), skip_mm_cache))
        ids, spans = [], []
        for token in raw["prompt_token_ids"]:
            if token != self.pad:
                ids.append(token)
                continue
            w, h = sizes[len(spans)]
            width = w * h // (self.stride ** 2) + int(self.bad_layout)
            spans.append(Position(len(ids), width))
            ids.extend([token] * width)
        hashes = ["uuid:" + k for k in keys]
        return [dict(type="multimodal", cache_salt=raw["cache_salt"], prompt_token_ids=ids,
                     mm_placeholders={"image": spans}, mm_hashes={"image": hashes[::-1] if self.swap else hashes},
                     mm_kwargs={"image": [None if self.omit else "pixels:" + k for k in keys]})]


def request(state, result, *, revision=0):
    req = Request(revision, key="logical", salt=state.salt)
    req.sampling_params.extra_args.update(state.transport())
    req.mm_features = [Feature(key, data) for key, data in
                       zip(result["mm_hashes"]["image"], result["mm_kwargs"]["image"], strict=True)]
    return req


def rank_worker(pipe, directory):
    with pipe, patch("tempfile.gettempdir", return_value=directory):
        rank = RankImages(0)
        while (item := pipe.recv()) is not None:
            rank.hydrate(item, item.sampling_params.extra_args["skydivelight_features"])
            pipe.send([f.data for f in item.mm_features])


class FeatureTests(unittest.IsolatedAsyncioTestCase):
    setup_engine = live.PublicSession.setup_engine

    def setUp(self):
        live.PublicSession.setUp(self)
        root = self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd()))
        self.enterContext(patch("tempfile.gettempdir", return_value=root))
        self.enterContext(patch.dict(sys.modules, {
            "vllm.multimodal.cache.base": NS(MultiModalProcessorOnlyCache=ProcessorOnly),
            "vllm.multimodal.inputs": NS(MultiModalKwargsItems=dict),
        }))
        self.feed, self.engine = self.setup_engine(Model.QWEN)
        self.feed.mm_processor_cache = ProcessorOnly()
        self.session = self.engine.session()
        self.state = self.session.options.render_state
        self.addCleanup(self.state.refs.directory.cleanup)
        self.renderer = Renderer(self.state.pad)
        self.feed.render_cmpl_async = self.renderer
        self.scheduler = FakeScheduler()
        self.scheduler.vllm_config = NS(parallel_config=NS(data_parallel_rank=0))

    async def build(self, frames, reuse=0, revision=0):
        raw = prompt(self.state.pad, frames, reuse)
        self.metrics = {}
        return await render(self.feed, raw, revision, self.state.salt, self.state, stats=self.metrics)

    async def test_cold_checks_then_only_new_pixels_and_mixed_positions(self):
        frames = [rgb(1, 1280, 736), rgb(2), rgb(3, 512, 256), rgb(4)]
        first = await self.build(frames[:1])
        self.assertTrue(self.state.stats["checked"])
        self.scheduler.add_request(request(self.state, first))
        await self.build(frames[:2], 1)
        await self.build(frames[:3], 2)
        self.renderer.seen.clear()
        actual = await self.build(frames, 3)
        self.assertEqual(self.renderer.seen, [(((256, 256),), False)])
        self.assertEqual(self.state.stats, dict(mode="delta", new=1, references=1, checked=False))
        self.assertEqual((self.metrics["reused"], self.metrics["images"]), (3, 4))
        self.assertEqual([(s.offset, s.length) for s in actual["mm_placeholders"]["image"]],
                         [(4, 920), (927, 64), (994, 128), (1125, 64)])
        native = await render(self.feed, prompt(self.state.pad, frames), 0, self.state.salt)
        for key in ("mm_hashes", "mm_placeholders", "prompt_token_ids"):
            self.assertEqual(actual[key], native[key])
        self.assertIsNone(actual["mm_kwargs"]["image"][0])
        req = request(self.state, actual)
        self.scheduler._rank_images.hydrate(req, self.state.transport()["skydivelight_features"])
        self.assertEqual([f.data for f in req.mm_features], native["mm_kwargs"]["image"])

    async def test_preheat_catch_up_and_handoff(self):
        seed = await self.session.prefill(live.MESSAGES, images=[rgb(1)])
        first = request(self.state, self.feed.warmed[0])
        first.resumable = False
        self.scheduler.add_request(first)
        next_seed = await self.session.catch_up(seed.history, live.MESSAGES, images=[rgb(2)])
        self.assertIsNone(self.feed.warmed[-1]["mm_kwargs"]["image"][0])
        self.assertIsNotNone(self.feed.warmed[-1]["mm_kwargs"]["image"][1])
        async with self.session.prepared(next_seed.history) as turn:
            self.feed.send("eos")
            done, = [item async for item in turn.events()]
        self.assertEqual(done.history.frame_seq, 2)
        self.assertEqual(self.feed.inputs[-1].prompt, self.feed.warmed[-1])
        self.assertIn("skydivelight_features", self.feed.inputs[-1].sampling_params.extra_args)

    async def test_pending_images_always_have_payloads_or_fail_and_orphans_do_not_publish(self):
        first = await self.build([rgb(1)])
        req = request(self.state, first, revision=1)
        self.scheduler.add_request(req)
        self.assertFalse(self.state.refs.confirmed())
        self.scheduler.add_request(request(self.state, first))
        self.assertEqual(len(self.state.refs.confirmed()), 1)
        pending = await self.build([rgb(1)], reuse=1, revision=1)
        self.assertIsNotNone(pending["mm_kwargs"]["image"][0])
        self.assertTrue(self.renderer.seen[-1][1])
        self.renderer.omit = True
        with self.assertRaisesRegex(RuntimeError, "uncommitted"):
            await self.build([rgb(2)], revision=1)
        self.assertEqual(len(self.state.parts), 1)

    async def test_lost_ack_reconnect_foreign_rank_and_session(self):
        a = rgb(1)
        self.scheduler.add_request(request(self.state, await self.build([a])))
        reused = await self.build([a], 1)
        self.assertIsNone(reused["mm_kwargs"]["image"][0])
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            RankImages(1).hydrate(request(self.state, reused),
                                  self.state.transport()["skydivelight_features"])
        other = self.engine.session().options
        self.addCleanup(other.render_state.refs.directory.cleanup)
        with self.assertRaisesRegex(RuntimeError, "foreign"):
            await render(self.feed, prompt(self.state.pad, [a], 1), 0, other.salt, self.state)
        cold = await render(self.feed, prompt(self.state.pad, [a], 1), 0, other.salt, other.render_state)
        self.assertIsNotNone(cold["mm_kwargs"]["image"][0])
        self.assertNotEqual(cold["mm_hashes"], reused["mm_hashes"])
        ack = Path(self.state.refs.directory.name) / "confirmed"
        ack.write_bytes(b"bad json")
        fallback = await self.build([a], 1)
        self.assertIsNotNone(fallback["mm_kwargs"]["image"][0])
        ack.unlink()
        self.assertIsNotNone((await self.build([a], 1))["mm_kwargs"]["image"][0])

    async def test_separate_process_publishes_then_resolves_a_confirmed_reference(self):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=rank_worker, args=(child, tempfile.gettempdir()))
        worker.start()
        child.close()
        try:
            for prefix in (0, 1):
                rendered = await self.build([rgb(1)], prefix)
                req = request(self.state, rendered)
                self.assertEqual(req.mm_features[0].data is None, bool(prefix))
                parent.send(req)
                self.assertTrue(await asyncio.to_thread(parent.poll, 10))
                self.assertEqual(parent.recv(), ["pixels:" + rgb(1).cache_key(self.state.salt)])
            parent.send(None)
            await asyncio.to_thread(worker.join, 10)
            self.assertEqual(worker.exitcode, 0)
        finally:
            parent.close()
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        self.state.refs.directory.cleanup()
        self.assertIsNotNone((await self.build([rgb(1)], 1))["mm_kwargs"]["image"][0])

    async def test_unavailable_confirmation_path_keeps_data_on_wire(self):
        with patch("tempfile.TemporaryDirectory", side_effect=OSError("not shared")):
            state = self.engine.session().options.render_state
        self.assertEqual(state.transport(), {})
        for prefix in (0, 1):
            result = await render(self.feed, prompt(state.pad, [rgb(1)], prefix), 0, state.salt, state)
            self.assertIsNotNone(result["mm_kwargs"]["image"][0])

    async def test_same_pixels_must_still_send_data_for_new_observation(self):
        first = await self.build([rgb(1)])
        self.scheduler.add_request(request(self.state, first))
        duplicate = await self.build([rgb(1), replace(rgb(1), seq=2)], 1)
        self.assertIsNone(duplicate["mm_kwargs"]["image"][0])
        self.assertIsNotNone(duplicate["mm_kwargs"]["image"][1])
        self.assertEqual(len(duplicate["mm_placeholders"]["image"]), 2)

    async def test_processor_patch_and_merge_define_the_cached_layout(self):
        vision = dict(patch_size=8, spatial_merge_size=2)
        self.feed.vllm_config = NS(model_config=NS(hf_config=NS(vision_config=vision)))
        self.state = self.engine.session().options.render_state
        self.addCleanup(self.state.refs.directory.cleanup)
        self.renderer.stride = 16
        frames = []
        for i in range(1, 5):
            frames.append(rgb(i))
            result = await self.build(frames, i - 1)
            self.assertEqual(self.state.stats["mode"], "delta")
            self.assertEqual(result["mm_placeholders"]["image"][-1].length, 256)
        self.assertFalse(self.state.stats["checked"])
        self.assertEqual(self.state.stats["new"], 1)
        native = await render(self.feed, prompt(self.state.pad, frames), 0, self.state.salt)
        self.assertEqual(result["prompt_token_ids"], native["prompt_token_ids"])
        vision["patch_size"] = 0
        self.assertIsNone(self.engine.session().options.render_state)

    async def test_native_layout_mismatch_resets_and_hash_reordering_is_rejected(self):
        self.renderer.bad_layout = True
        full = await self.build([rgb(1)])
        self.assertEqual(self.state.stats["mode"], "full")
        self.assertTrue(self.metrics["fallback"])
        self.assertEqual(self.metrics["new"], 1)
        self.assertFalse(self.state.parts)
        self.assertEqual(full["mm_placeholders"]["image"][0].length, 65)
        self.renderer.bad_layout = False
        self.renderer.swap = True
        with self.assertRaisesRegex(RuntimeError, "identity"):
            await self.build([rgb(1), rgb(2)])

    async def test_same_bytes_different_geometry_and_bounded_rank(self):
        a = rgb(1, 512, 256)
        b = replace(a, seq=2, width=256, height=512)
        batch = await self.build([a, b])
        self.assertEqual(len(self.state.parts), 2)
        rank = RankImages(0, limit=1)
        rank.hydrate(request(self.state, batch), self.state.transport()["skydivelight_features"])
        rendered = await self.build([a, b], 2)
        self.assertIsNone(rendered["mm_kwargs"]["image"][0])
        self.assertIsNotNone(rendered["mm_kwargs"]["image"][1])

    async def test_deepseek_uses_native_renderer_and_verifies_image_order(self):
        feed, engine = self.setup_engine(Model.DEEPSEEK)
        feed.mm_processor_cache = ProcessorOnly()
        self.assertIsNone(engine.session().options.render_state)
        worker = Renderer(feed.tokenizer.vocab["<｜deepseek_image｜>"])
        feed.render_cmpl_async = worker
        source = prompt(worker.pad, [rgb(1), rgb(2)])
        await render(feed, source, 1, "ds")
        self.assertEqual(worker.seen, [(((256, 256), (256, 256)), True)])
        worker.swap = True
        with self.assertRaisesRegex(RuntimeError, "identity"):
            await render(feed, source, 1, "ds")
