import asyncio
from dataclasses import replace
import unittest

from server.harness.live import LiveHarness
from server.actions.desktop import Desktop
from server.memory.history import Compression, History
from shared.events import Control

from tests.server.fakes import SCOPE, GRANT, MockEngine, observe, words
from tests.server.test_live import Run, OPTIONS, until


async def summary(entries):
    return "synthetic summary"


def policy(threshold=32, accept=True, timeout=1):
    return Compression(threshold, timeout, summary, lambda entries, text: accept)


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_warm_during_foreground_then_catch_up_and_one_owner(self):
        run = Run(self, policy=policy())
        run.engine.gate.clear()
        first = await run.start()
        first.content(0, "initial")
        await run.command()
        first.end()
        candidate = await run.engine.warmed.get()
        self.assertIsNot(candidate, first.session)
        second = await run.start(11)
        self.assertIs(second.session, first.session)
        second.content(0, "tail")
        await run.command()
        run.engine.gate.set()
        await until(lambda: run.memory.job.done())
        self.assertIs(run.h.session, first.session)
        self.assertTrue(run.h.commands.empty())
        second.end()
        await until(lambda: len(run.h.results) == 2)
        third = await run.start(None, words(2, "new"))
        self.assertIs(third.session, candidate)
        self.assertEqual(third.mode, "prepared")
        self.assertEqual([img.seq for img in third.images], [10, 11])
        self.assertEqual(third.messages[0], first.messages[0])
        self.assertIn("synthetic summary", str(third.messages))
        self.assertIn("Stay on standby", str(third.messages))
        self.assertNotIn("initial", str(third.messages))
        self.assertIn("tail", str(third.messages))
        self.assertIn("new", str(third.messages))
        self.assertEqual(run.memory.generation, 0)
        third.emit(0)
        action = await run.command()
        self.assertEqual(run.memory.generation, 1)
        self.assertEqual((action.basis.frame.seq, action.generation), (11, 0))
        self.assertTrue(run.h.commands.empty())

    async def test_failed_or_timed_out_candidate_does_not_replace_foreground(self):
        for failure in ("reject", "timeout", "prepared"):
            with self.subTest(failure=failure):
                run = Run(self, policy=policy(accept=failure != "reject", timeout=0.02))
                first = await run.start()
                first.end()
                await until(lambda: run.memory.job and run.memory.job.done())
                if failure == "timeout":
                    run.engine.gate.clear()
                if failure == "prepared":
                    def fail(history):
                        raise RuntimeError("expired")
                    run.memory.candidate.prepared = fail
                next_turn = await run.start(11)
                self.assertEqual(next_turn.mode, "resume")
                self.assertIs(next_turn.session, first.session)
                self.assertEqual(next_turn.seq, 11)
                self.assertTrue(run.memory.failure)
                self.assertEqual([e.image.seq for e in run.memory.entries], [10, 11])
                await run.close()

    async def test_wrong_scope_coverage_and_expired_generation(self):
        run = Run(self, policy=policy())
        first = await run.start()
        first.end()
        await until(lambda: run.memory.job and run.memory.job.done())
        expected, candidate = run.memory.checkpoint(), run.memory.candidate
        for other in (replace(expected, history_seq=100),
                      replace(expected, scope=replace(SCOPE, epoch=2)),
                      replace(expected, memory_generation=5)):
            self.assertFalse(run.memory.activate(other, candidate))
        self.assertFalse(run.memory.activate(expected, run.session))
        await run.h.control(Control(SCOPE, 1, "cancel"))
        self.assertFalse(run.memory.activate(expected, candidate))

    async def test_threshold_no_evidence_and_no_history_ref(self):
        run = Run(self, policy=policy(33))
        first = await run.start()
        run.source.send(observe(11, words(1, "accepted")))
        await first.added.get()
        first.settle()
        first.content(1, "reply")
        await run.command()
        first.end(reason="length")
        await until(lambda: bool(run.h.results))
        self.assertIsNone(run.memory.job)
        run.memory.start(None, [])
        self.assertIsNone(run.memory.job)
        second = await run.start(12)
        self.assertEqual(second.mode, "turn")
        self.assertEqual([img.seq for img in second.images], [10, 11, 12])
        self.assertIn("accepted", str(second.messages))
        self.assertIn("reply", str(second.messages))

    async def test_cancel_discards_slow_candidate(self):
        run = Run(self, policy=policy())
        run.engine.gate.clear()
        first = await run.start()
        first.end()
        await run.engine.warmed.get()
        job = run.memory.job
        await run.h.control(Control(SCOPE, 1, "cancel"))
        self.assertTrue(job.cancelled())
        self.assertIsNone(run.memory.job)
        second = await run.start(11)
        self.assertIs(second.session, run.session)

    def test_missing_capabilities_and_invalid_settings(self):
        engine = MockEngine()
        for bad in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                policy(bad)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                policy(timeout=bad)
        for key in ("parsed_events", "stream_type", "stream_say", "append_while_thinking",
                    "interrupt_public_output", "early_tool_commit"):
            with self.assertRaises(ValueError):
                LiveHarness(GRANT, replace(engine.capabilities, **{key: False}),
                            Desktop(SCOPE), History(SCOPE, engine, OPTIONS))
        engine.capabilities = replace(engine.capabilities, prefill_handoff=False)
        with self.assertRaises(ValueError):
            History(SCOPE, engine, OPTIONS, policy())
