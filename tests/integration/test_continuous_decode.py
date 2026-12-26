"""Harness + resident adapter with synthetic pixels, tokens and CLI receipts."""

import asyncio
from unittest import IsolatedAsyncioTestCase

from inference.api import Finished, SessionOptions
from inference.models import Model
from inference.service import LocalEngine
from inference.vllm_backend.engine import VLLM
from server.actions.desktop import Desktop
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.history import History
from server.memory.window import LongContext
from server.observation.live import Cadence, Schedule
from shared.events import Control
from tests.engine.test_continuous_stream import PersistentFeed
from tests.engine.test_features import Renderer
from tests.integration.model_stream import transport
from tests.server.fakes import GRANT, SCOPE, mock_bridge, observe, words
from tests.server.test_live import until


class LiveContinuation(IsolatedAsyncioTestCase):
    async def test_summary_catchup_and_promotion_have_private_physical_streams(self):
        policy = LongContext(limit=16000, reserve=1000, threshold=5000, warning=4000,
                             high=8000, target=3100, ideal=3300, handover=4000, emergency=4500,
                             gap=500, min_saved=500, keep=1, prefill_import=False)
        for model in Model:
            async with transport(model, timeout=10) as script:
                fg, bg = PersistentFeed(model), PersistentFeed(model)
                fg.tokenizer = bg.tokenizer = script.tokenizer
                front, back = (LocalEngine(VLLM(model, f, 1, continuous_idle_s=8)) for f in (fg, bg))
                history = ContinuousHistory(SCOPE, front, SessionOptions(), background=back, policy=policy)
                h = LiveHarness(GRANT, front.capabilities, Desktop(SCOPE), history, bridge_factory=mock_bridge)
                ends = asyncio.Queue()
                cmd = "".join(script.desktop("key('Left')"))

                async def run():
                    async for event in h.run():
                        if isinstance(event, Finished):
                            ends.put_nowait(event)

                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(run())
                    try:
                        for seq, speech in [(10, words(1, "x" * 5500, "draft")),
                                            (11, words(2, "check only")),
                                            (12, words(1, "during", uid="second"))]:
                            h.ingest(observe(seq, speech))
                            fg.send("</think>" + cmd, "eos")
                            _, action = await h.commands.get()
                            self.assertEqual(action.basis.frame.seq, seq)
                            await ends.get()
                            if seq == 11:
                                await until(lambda: len(bg.inputs) == 1)
                        self.assertEqual(len(fg.starts), 1)
                        bg.send("</think>Follow the confirmed task. Earlier input is still pending verification.",
                                "eos", "</think>OK", "eos", "</think>OK", "eos")
                        ready = await history.job
                        self.assertEqual(ready.cursor, 3)
                        self.assertEqual(len(bg.starts), 2)
                        self.assertTrue(h.commands.empty())
                        h.ingest(observe(13, words(1, "after handoff", uid="third")))
                        bg.send("</think>" + cmd, "eos")
                        _, action = await h.commands.get()
                        self.assertEqual(action.basis.frame.seq, 13)
                        await ends.get()
                        self.assertEqual(history.generation, 1)
                        self.assertEqual(len(bg.starts), 2)
                        salts = [i.prompt["cache_salt"] for i in bg.inputs]
                        self.assertNotEqual(salts[0], salts[1])
                        self.assertTrue(all(s == salts[1] for s in salts[2:]))
                        self.assertNotIn(fg.inputs[0].prompt["cache_salt"], salts)
                        self.assertEqual([i.sampling_params.extra_args["logical_turn"]
                                          for i in bg.inputs], [0, 0, 1, 2])
                        self.assertTrue(h.commands.empty())
                    finally:
                        await h.control(Control(SCOPE, 1, "revoke"))
                for feed in (fg, bg):
                    self.assertCountEqual(feed.starts, feed.stops)

    async def test_observation_stays_fresh_while_previous_action_is_in_flight(self):
        for model in Model:
            async with transport(model) as script:
                feed = PersistentFeed(model)
                feed.tokenizer = script.tokenizer
                backend = VLLM(model, feed, 1, continuous_idle_s=5, vision_prefetch="encoder")
                feed.render_cmpl_async = Renderer(backend.template.pad)
                engine = LocalEngine(backend)
                history = History(SCOPE, engine, SessionOptions())
                desktop = Desktop(SCOPE)
                h = LiveHarness(GRANT, engine.capabilities, desktop, history, bridge_factory=mock_bridge)
                clock = [0]
                h.configure_observations(Schedule(Cadence(1, change=False), clock=lambda: clock[0]))
                seen, ends = [], asyncio.Queue()
                h.on_observed = seen.append

                async def run():
                    async for event in h.run():
                        if isinstance(event, Finished):
                            ends.put_nowait(event)

                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(run())
                    try:
                        h.ingest(observe(10, words(1, "start")))
                        await feed.reads.get()
                        cmd = "".join(script.desktop("key('Left')"))
                        feed.send("</think>" + cmd)
                        _, first = await h.commands.get()
                        self.assertEqual(first.basis.frame.seq, 10)
                        # 1 Hz with immediate observation after EOS. Decode can
                        # end 50 ms into the cycle, before even half a period.
                        clock[0] = 50_000_000
                        h.ingest(observe(11))
                        await feed.probed.wait()
                        self.assertNotIn(11, seen)
                        # This second frame supersedes the preview before submission.
                        h.ingest(observe(12, words(1, "next command", uid="second")))
                        feed.send("eos")
                        done = await ends.get()
                        self.assertEqual(done.history.frame_seq, 10)
                        nxt = await feed.reads.get()
                        ids = nxt.prompt["prompt_token_ids"]
                        self.assertIn("next command", feed.tokenizer.decode(ids, skip_special_tokens=False))
                        self.assertEqual(nxt.sampling_params.extra_args["resume_after"], done.context_tokens)
                        feed.send("</think>" + cmd, "eos")
                        _, second = await h.commands.get()
                        result = await ends.get()
                        self.assertEqual((second.basis.frame.seq, second.basis.revision), (12, 0))
                        self.assertNotEqual(first.basis.request_id, second.basis.request_id)
                        self.assertIn(first.action_id, desktop.pending)
                        self.assertNotIn(11, seen)
                        self.assertEqual(seen, [10, 12])
                        self.assertEqual(len(feed.starts), 1)
                        self.assertEqual(dict(result.revisions[0].vision)["prefetch_miss"], "changed")
                    finally:
                        await h.control(Control(SCOPE, 1, "revoke"))
                self.assertEqual(feed.starts, feed.stops)
