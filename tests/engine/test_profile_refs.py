"""Deployment and exact RGB history checks, without importing or loading vLLM."""
import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from inference.api import HistoryUnavailable, RGB
from inference.ipc.identity import runtime_digest
from inference.ipc.wire import Channel
from inference.models import Model
from inference.models.base import Prompt
from inference.runtime.history import History
from inference.vllm_backend.engine import engine_options, runtime_profile


class Loop:
    def __init__(self):
        self.buffer = bytearray()

    def is_closing(self):
        return False

    def write(self, data):
        self.buffer.extend(data)


class ProfileAndRefs(unittest.IsolatedAsyncioTestCase):
    def test_qwen_dp2_profile_and_deployment_changes(self):
        with tempfile.TemporaryDirectory() as root:
            weights = Path(root)
            (weights / "tokenization_qwen4.py").touch()
            opts = engine_options(Model.QWEN, weights, ranks=2, tp=1, speculative="mtp", trust_local_tokenizer=False)
            opts["max_model_len"] = 1048576
            first = runtime_profile(weights, opts, SimpleNamespace())
            self.assertEqual((first["dp"], first["tp"], first["method"]), (2, 1, "mtp"))
            self.assertNotIn(str(weights), str(first))
            for name, val in (("graph", "FULL"), ("kv", "fp8"), ("dp", 1), ("draft", 9)):
                self.assertNotEqual(runtime_digest(first), runtime_digest({**first, name: val}))

    def test_prefix_and_seed_replacements_invalidate(self):
        for field in ("prefix", "frame", "seed"):
            history = History()
            prompt = Prompt((1, 2), (RGB(7, 256, 256, b"abc"*65536),))
            seed = ({"role": "user", "content": "initial"},)
            ref = history.store(prompt, (), seed=seed)
            original = history.resolve(ref, prepared=True)
            if field == "seed":
                seed[0]["content"] = "different"
            else:
                new = (replace(prompt, ids=(2, 1)) if field == "prefix" else
                       replace(prompt, images=(RGB(7, 256, 256, b"def"*65536),)))
                history._latest = replace(original, prompt=new)
            with self.assertRaises(HistoryUnavailable):
                history.resolve(ref, prepared=True)

    async def test_exact_reuse_is_local_and_bounded(self):
        stream, out = asyncio.StreamReader(), Loop()
        tx, rx = Channel(None, out), Channel(stream, None)
        tx.sent.capacity = rx.received.capacity = 3 * 65536
        a, b = RGB(1, 256, 256, b"abc"*65536), RGB(1, 256, 256, b"def"*65536)
        tx.write("full", images=[a, a, b, a])
        stream.feed_data(out.buffer)
        received = (await rx.read(allow_frames=True))["images"]
        self.assertEqual(received, (a, a, b, a))
        self.assertIs(received[0], received[1])
        self.assertEqual((tx.reused_images, tx.inline_images, tx.rgb_bytes), (2, 2, 6 * 65536))
        out.buffer.clear()
        tx.write("hit", images=[a])
        stream.feed_data(out.buffer)
        with self.assertRaisesRegex(ConnectionError, "unavailable"):
            await Channel(stream, None).read(allow_frames=True)

    async def test_capacity_plus_one_reuses_every_available_frame_in_order(self):
        stream, out = asyncio.StreamReader(), Loop()
        tx, rx = Channel(None, out), Channel(stream, None)
        tx.sent.capacity = rx.received.capacity = 5 * 3 * 65536
        images = tuple(RGB(i, 256, 256, bytes([i]) * (3 * 65536)) for i in range(6))
        for frame in images:
            tx.write("one", images=[frame])
            stream.feed_data(out.buffer)
            out.buffer.clear()
            await rx.read(allow_frames=True)
        tx.write("rebuild", images=images)
        stream.feed_data(out.buffer)
        self.assertEqual((await rx.read(allow_frames=True))["images"], images)
        self.assertEqual((tx.reused_images, tx.inline_images), (5, 7))
        self.assertEqual(list(tx.sent.entries), list(rx.received.entries))
        self.assertEqual(len(rx.received.entries), 5)

    async def test_reject_changed_bytes_before_admission(self):
        stream, out = asyncio.StreamReader(), Loop()
        Channel(None, out).write("new", images=[RGB(1, 256, 256, b"123"*65536)])
        out.buffer[-1] ^= 1
        stream.feed_data(out.buffer)
        with self.assertRaisesRegex(ConnectionError, "content mismatch"):
            await Channel(stream, None).read(allow_frames=True)
