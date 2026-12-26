"""Run the actual session, IPC and vLLM adapter against a controlled token source."""

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from inference.api import SessionOptions, HistoryUnavailable
from inference.ipc import Resident, Target, connect
from inference.models import Model
from inference.service import LocalEngine
from inference.vllm_backend.engine import VLLM
from . import test_public_session as live
from .test_features import Renderer, rgb
from .test_scheduler import FakeScheduler, Request, Status


class PersistentFeed(live.Feed):
    def __init__(self, model):
        super().__init__(model)
        self.starts = []
        self.stops = []
        self.reads = asyncio.Queue()
        self.probed = asyncio.Event()
        self.unblock = asyncio.Event()
        self.unblock.set()

    async def generate(self, inputs, params, request_id, *, data_parallel_rank):
        if isinstance(inputs, dict):
            self.probed.set()
            await self.unblock.wait()
            async for out in super().generate(inputs, params, request_id, data_parallel_rank=data_parallel_rank):
                yield out
            return
        self.starts.append(request_id)
        try:
            item = None
            while True:
                item = item or await anext(inputs)
                self.inputs.append(item)
                self.reads.put_nowait(item)
                item = None
                while True:
                    event = await self.script.get()
                    if event == "pending":
                        pending = await anext(inputs)
                        self.inputs.append(pending)
                        self.reads.put_nowait(pending)
                        continue
                    reason, marker = None, None
                    if event == "eos":
                        ids, reason = [params.stop_token_ids[0]], "stop"
                    elif event == "cut":
                        item = await anext(inputs)
                        ids, reason, marker = self.ids("x"), "stop", "skydivelight:continue:1"
                    elif event == "length":
                        ids, reason = self.ids("x"), "length"
                    else:
                        ids = self.ids(event)
                    yield NS(request_id=request_id, finished=False, outputs=[
                        NS(token_ids=ids, finish_reason=reason, stop_reason=marker)])
                    if reason:
                        break
        finally:
            self.stops.append(request_id)
            await inputs.aclose()


class StreamTests(IsolatedAsyncioTestCase):
    setUp = live.PublicSession.setUp

    async def asyncSetUp(self):
        await self.enterAsyncContext(asyncio.timeout(8))

    def start(self, model, **options):
        self.feed = PersistentFeed(model)
        self.backend = VLLM(model, self.feed, 1, **options)
        self.session = LocalEngine(self.backend).session()
        self.addAsyncCleanup(self.session.close)
        return self.session

    async def test_loaded_stream_defaults_and_overrides(self):
        for model in Model:
            for overrides, expected in (
                ({}, (15, "processor", True)),
                (dict(continuous_idle_s=0), (0, "off", False)),
                (dict(vision_prefetch="off"), (15, "off", True)),
                (dict(incremental_worker=False), (15, "processor", False)),
                (dict(continuous_idle_s=1.5, vision_prefetch="encoder"), (1.5, "encoder", True)),
            ):
                with self.subTest(model=model, options=overrides):
                    feed = PersistentFeed(model)
                    feed.check_health, feed.shutdown = AsyncMock(), Mock()
                    create = Mock(return_value=feed)
                    with patch("inference.vllm_backend.engine.check_runtime"), patch.dict(sys.modules, {
                        "vllm.config.reasoning": NS(ReasoningConfig=NS),
                        "vllm.engine.arg_utils": NS(AsyncEngineArgs=NS),
                        "vllm.v1.engine.async_llm": NS(AsyncLLM=NS(from_engine_args=create)),
                    }):
                        backend = await VLLM.load(model, Path.cwd(), version="test", **overrides)
                    ttl, mode, incremental = expected
                    args, = create.call_args.args
                    self.assertEqual(args.scheduler_cls,
                                     "inference.vllm_backend.native.StreamingScheduler")
                    self.assertEqual(getattr(args, "worker_cls", None),
                                     "inference.vllm_backend.worker.ContinuousWorker" if incremental else None)
                    self.assertEqual((backend.idle_s, backend.vision_prefetch), (ttl, mode))
                    self.assertEqual(backend.capabilities.continuous, bool(ttl))
                    self.assertEqual(backend.capabilities.vision_prefetch, mode != "off")
                    if ttl:
                        self.assertEqual(tuple(backend.runtime[k] for k in (
                            "continuous_idle_s", "vision_prefetch", "incremental_worker")), expected)
                    backend.close()
                    feed.shutdown.assert_called_once()

    async def test_default_prefetch_survives_turn_without_gpu_probe(self):
        for model in Model:
            s = self.start(model)
            self.feed.render_cmpl_async = Renderer(self.backend.template.pad)
            async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
                await self.feed.reads.get()
                self.assertTrue(turn.prepare_image(rgb(2)))
                await s._stream.preview._job
                self.feed.send("eos")
                done, = [event async for event in turn.events()]
            async with s.resume(done.history, "fresh", image=rgb(2).resequence(3)) as turn:
                self.feed.send("eos")
                result, = [event async for event in turn.events()]
            stats = dict(result.revisions[0].vision)
            self.assertEqual((stats["native_turn"], stats["mode"], result.history.frame_seq), (1, "prepared", 3))
            self.assertFalse(self.feed.probed.is_set())
            self.assertEqual(len(self.feed.starts), 1)

    async def test_turn_after_cut_budget_receipts_history_and_expiry(self):
        for model in Model:
            session = self.start(model)
            head, tail = live.wire(model, value="hello")
            async with session.turn(live.MESSAGES, images=[rgb(1)], tools=live.TOOLS,
                                    options=SessionOptions(thinking=25)) as turn:
                first_id = turn.id
                ticket = turn.append("change", image=rgb(2))
                self.feed.send("initial", "cut", "next</think>", head + tail, "eos")
                *_, tool, done = [item async for item in turn.events()]
                self.assertEqual(ticket.status, "applied")
                self.assertEqual(done.committed_calls, (tool.call_id,))
            self.assertEqual(self.feed.stops, [])
            with self.assertRaisesRegex(ValueError, "one result"):
                async with session.resume(done.history, "third"):
                    self.fail()
            results = (dict(role="tool", content="ack", tool_call_id=tool.call_id),)
            async with session.resume(done.history, "third", tool_results=results) as turn:
                self.assertNotEqual(turn.id, first_id)
                self.assertEqual(turn.frame_seq, 2)
                self.feed.send("answer</think>ok", "eos")
                message, second = [e async for e in turn.events()]
                self.assertEqual((message.revision, message.text), (0, "ok"))
                self.assertEqual(second.history.frame_seq, 2)
            self.assertEqual(self.feed.starts, ["skydivelight-live-" + first_id])
            native = self.feed.inputs[-1]
            args = native.sampling_params.extra_args
            self.assertEqual((args["logical_turn"], args["revision"]), (1, 0))
            self.assertEqual(args["resume_after"], done.context_tokens)
            self.assertEqual(native.sampling_params.thinking_token_budget, 128)
            self.assertNotIn("multi_modal_data", native.prompt)
            tokens = native.prompt["prompt_token_ids"]
            text = self.feed.tokenizer.decode(tokens, skip_special_tokens=False)
            self.assertIn("[ack]", text)
            self.assertNotIn("initial", text)
            self.assertEqual(second.context_tokens, done.context_tokens + len(tokens) + second.generated_tokens)
            with self.assertRaises(HistoryUnavailable):
                async with session.resume(done.history, "reuse"):
                    self.fail()
            # Force a cold restart from two immutable chunks. Nothing is replayed publicly.
            await session._stream.close()
            async with session.resume(second.history, "last", image=rgb(3)) as turn:
                self.feed.send("eos")
                final, = [e async for e in turn.events()]
                self.assertEqual(final.committed_calls, ())
            full = self.feed.inputs[-1].prompt
            self.assertEqual(len(full["multi_modal_data"]["image"]), 3)
            ids = full["prompt_token_ids"]
            expected = (self.feed.inputs[0].prompt["prompt_token_ids"] + self.feed.ids("initialx")
                        + self.feed.inputs[1].prompt["prompt_token_ids"]
                        + self.feed.ids("next</think>" + head + tail) + [self.backend.template.eos]
                        + tokens + self.feed.ids("answer</think>ok") + [self.backend.template.eos])
            self.assertEqual(ids[:second.context_tokens], expected)
            await session.close()
            self.assertEqual(self.feed.starts, self.feed.stops)

    async def test_eos_racing_sent_input_never_crosses_the_next_turn(self):
        s = self.start(Model.DEEPSEEK)
        async with s.turn(live.MESSAGES, images=(rgb(1),)) as turn:
            update = turn.append("not admitted", image=rgb(2))
            self.feed.send("pending", "eos")
            done, = [e async for e in turn.events()]
        self.assertEqual(update.status, "not_applied")
        self.assertEqual(self.feed.starts, self.feed.stops)
        async with s.resume(done.history, "fresh", image=rgb(3)) as turn:
            self.feed.send("length")
            done, = [e async for e in turn.events()]
        self.assertIsNone(done.history)
        self.assertEqual(len(self.feed.starts), 2)
        self.assertEqual(self.feed.starts, self.feed.stops)
        self.assertNotIn("not admitted", self.feed.tokenizer.decode(
            self.feed.inputs[-1].prompt["prompt_token_ids"], skip_special_tokens=False))

    async def test_32_turns_match_full_resubmission_ids_and_expanded_grid(self):
        for model in Model:
            s = self.start(model)
            legacy = live.Feed(model)
            baseline = LocalEngine(VLLM(model, legacy, 1, continuous_idle_s=0)).session()
            self.addAsyncCleanup(baseline.close)
            for feed in (self.feed, legacy):
                feed.render_cmpl_async = Renderer(self.backend.template.pad)
            refs, restored, spans = [None, None], [], []
            for seq in range(1, 33):
                image = rgb(seq, 256 if seq % 2 else 512)
                for i, (session, feed) in enumerate(((s, self.feed), (baseline, legacy))):
                    op = (session.turn(live.MESSAGES, images=[image]) if seq == 1
                          else session.resume(refs[i], str(seq), image=image))
                    async with op as turn:
                        feed.send("eos")
                        done, = [e async for e in turn.events()]
                        refs[i] = done.history
                    prompt = feed.inputs[-1].prompt
                    native = prompt["mm_placeholders"]["image"]
                    if i == 0:
                        self.assertEqual(len(native), 1)
                        spans.append((native[0].offset + len(restored), native[0].length))
                        restored.extend(prompt["prompt_token_ids"])
                        self.assertEqual(done.context_tokens, len(restored) + 1)
                    else:
                        self.assertEqual(prompt["prompt_token_ids"], restored)
                        self.assertEqual([(p.offset, p.length) for p in native], spans)
                        self.assertEqual(done.context_tokens, len(restored) + 1)
                restored.append(self.backend.template.eos)
            self.assertEqual(len(self.feed.starts), 1)
            for feed, expected in ((self.feed, 32), (legacy, 528)):
                self.assertEqual(sum(len(i.prompt["mm_hashes"]["image"]) for i in feed.inputs),
                                 expected)
            await s.close()

    async def test_idle_expiry_and_cancel(self):
        s = self.start(Model.QWEN, continuous_idle_s=0.01)
        async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
            self.feed.send("eos")
            done, = [e async for e in turn.events()]
        while not self.feed.stops:
            await asyncio.sleep(.002)
        async with s.resume(done.history, "fresh", image=rgb(2)) as turn:
            self.feed.send("live")
            self.assertTrue(await turn.wait_started())
            await turn.cancel()
        self.assertIsNone(turn.result.history)
        self.assertEqual(self.feed.starts, self.feed.stops)
        self.assertEqual(len(self.feed.starts), 2)

    async def test_encoder_probe_parallel_no_wait_and_exact_rebase(self):
        for model in Model:
            s = self.start(model, vision_prefetch="encoder")
            renderer = Renderer(self.backend.template.pad)
            self.feed.render_cmpl_async = renderer
            self.feed.unblock.clear()
            async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
                await self.feed.reads.get()
                self.assertFalse(turn.prepare_image(rgb(1)))
                self.assertTrue(turn.prepare_image(rgb(2, 512)))
                self.assertFalse(turn.prepare_image(rgb(3)))
                await self.feed.probed.wait()
                self.feed.send("still decoding")
                self.assertTrue(await turn.wait_started())
                self.assertFalse(self.feed.unblock.is_set())
                ticket = turn.append("latest feedback", image=rgb(2, 512))
                self.feed.send("cut", "final", "eos")
                rows = [e async for e in turn]
                self.assertEqual(ticket.status, "applied")
                self.assertEqual(rows[-1].frame_seq, 2)
                rev = dict(turn.result.revisions[1].vision)
                self.assertEqual((rev["mode"], rev["encoder_probe_done"]), ("prepared", 0))
                self.assertEqual(len(renderer.seen), 2)
                from inference.vllm_backend.multimodal import render
                exact = await render(self.feed, self.backend.template.update("latest feedback", rgb(2, 512)),
                                     1, s.options.salt)
                self.assertEqual(self.feed.inputs[1].prompt, exact)
            await s.close()

    async def test_ipc_preparation_is_not_an_observation_and_survives_eos(self):
        self.start(Model.QWEN, vision_prefetch="encoder")
        self.feed.render_cmpl_async = Renderer(self.backend.template.pad)
        resident = Resident(self.backend, lease="private", version="fixture")
        self.addAsyncCleanup(resident.close)
        server = await asyncio.start_server(resident.accept, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        target = Target(Path("unused"), "private", Model.QWEN.value, "fixture", 0)
        async with server, connect(target, _dial=lambda _: asyncio.open_connection("127.0.0.1", port)) as e:
            s = e.session()
            async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
                self.assertTrue(turn.prepare_image(rgb(2)))
                await self.feed.probed.wait()
                self.feed.send("eos")
                done, = [e async for e in turn.events()]
                self.assertEqual(len(done.revisions), 1)
                self.assertEqual(done.history.frame_seq, 1)
            async with s.resume(done.history, "current", image=rgb(2)) as turn:
                self.feed.send("eos")
                done, = [e async for e in turn.events()]
                self.assertEqual(done.history.frame_seq, 2)
                stats = dict(done.revisions[0].vision)
                self.assertEqual((stats["encoder_probe_done"], stats["native_turn"]), (1, 1))
            self.assertEqual(len(self.feed.starts), 1)
            self.assertEqual(len(self.feed.warmed), 1)
        while self.feed.starts != self.feed.stops:
            await asyncio.sleep(.001)

    async def test_changed_pixels_never_reuse_preview(self):
        s = self.start(Model.DEEPSEEK)
        self.feed.render_cmpl_async = Renderer(self.backend.template.pad)
        async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
            await self.feed.reads.get()
            self.assertTrue(turn.prepare_image(rgb(2)))
            await s._stream.preview._job
            actual = rgb(3).resequence(2)
            turn.append("now", image=actual)
            self.feed.send("cut", "x", "eos")
            _ = [e async for e in turn]
            self.assertEqual(dict(turn.result.revisions[1].vision)["prefetch_miss"], "changed")
            self.assertEqual(self.feed.inputs[-1].prompt["mm_hashes"]["image"],
                             ["uuid:" + actual.cache_key(s.options.salt)])

    async def test_failed_preview_retains_authoritative_input(self):
        s = self.start(Model.QWEN)
        renderer = Renderer(self.backend.template.pad)
        self.feed.render_cmpl_async = renderer
        async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
            await self.feed.reads.get()
            renderer.omit = True
            self.assertTrue(turn.prepare_image(rgb(2)))
            await s._stream.preview._job
            renderer.omit = False
            update = turn.append("ordinary", image=rgb(2))
            self.feed.send("cut", "next", "eos")
            _ = [item async for item in turn]
            self.assertEqual(update.status, "applied")
            stats = dict(turn.result.revisions[1].vision)
            self.assertEqual((stats["mode"], stats["prefetch_error"]), ("full", "RuntimeError"))

    async def test_invalid_resume_does_not_consume_parked_ticket(self):
        s = self.start(Model.QWEN)
        async with s.turn(live.MESSAGES, images=[rgb(1)]) as turn:
            self.feed.send("eos")
            done, = [event async for event in turn.events()]
        with self.assertRaises(ValueError):
            async with s.resume(done.history, "bad", options=SessionOptions(reset_on_frame=True)):
                self.fail()
        async with s.resume(done.history, "valid") as turn:
            self.feed.send("eos")
            _ = [event async for event in turn.events()]
        self.assertEqual(len(self.feed.starts), 1)
        self.assertEqual(self.feed.inputs[-1].sampling_params.extra_args["logical_turn"], 1)


class SchedulerTests(TestCase):
    def test_validate_optional_profile(self):
        from inference.vllm_backend.engine import validate_streaming
        for ttl, mode in ((0, "off"), (5, "processor"), (.25, "encoder")):
            validate_streaming(ttl, mode)
        for ttl, mode in ((0, "encoder"), (-1, "off"), (True, "off"), (float("inf"), "processor"),
                          (float("nan"), "processor"), (1, "unknown")):
            with self.assertRaises(ValueError):
                validate_streaming(ttl, mode)

    def test_logical_reset_after_eos_then_regular_append_budget(self):
        class Native(FakeScheduler):
            def add_request_native(self, item):
                self.add_request(item)
                if self.requests["id"].streaming_queue:
                    self.requests["id"].status = Status.RUNNING
                    return self._update_request_as_session(
                        self.requests["id"], self.requests["id"].streaming_queue.popleft())

        s, r = Native(), Request()
        class DraftCounter:
            @classmethod
            def new(cls, num):
                return cls()

        s.num_spec_tokens = 3
        r.spec_decode_metrics = old = DraftCounter()
        s.dropped_streaming_updates = []
        r.sampling_params.extra_args.update(continuous=True, eos=0)
        s.add_request(r)
        s._update_request_with_output(r, [4, 5])
        s._update_request_with_output(r, [0])
        r.status = Status.WAITING_FOR_STREAMING_REQ
        second = Request(1)
        second.sampling_params.extra_args.update(continuous=True, eos=0, logical_turn=1,
                                                 revision=0, resume_after=999)
        s.add_request(second)
        self.assertEqual(s.dropped_streaming_updates, [r])
        second.sampling_params.extra_args["resume_after"] = 5
        second.sampling_params.thinking_token_budget = 6
        self.assertTrue(s.add_request_native(second))
        self.assertIsNot(r.spec_decode_metrics, old)
        self.assertEqual(r.prompt_token_ids, [1, 2, 4, 5, 0, 99, 80, 81, 82, 83])
        self.assertEqual(r.mm_features[0].mm_position.offset, 7)
        state = r.skydivelight
        self.assertEqual((state.turn, state.revision, state.spent), (1, 0, 0))
        self.assertEqual((r.max_tokens, r.sampling_params.thinking_token_budget), (24, 6))
        self.assertIsNone(r.stop_reason)
        s.add_request(Request(1))
        self.assertFalse(r.streaming_queue)
        update = Request(1)
        update.sampling_params.extra_args.update(logical_turn=1)
        s.add_request(update)
        self.assertTrue(s._update_request_with_output(r, [7, 8])[1])
        self.assertTrue(s._update_request_as_session(r, r.streaming_queue.popleft()))
        self.assertEqual((r.max_tokens, r.sampling_params.thinking_token_budget), (22, 4))
