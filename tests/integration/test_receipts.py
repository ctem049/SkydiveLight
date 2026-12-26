"""Fault injection at the CLI / Harness boundary, without any physical inputs."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from inference.api import Finished, HistoryUnavailable
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.harness.segment import public_caption
from server.memory.history import History
from shared.events import Control
from tests.server.fakes import GRANT, SCOPE, FakeBridge, MockEngine, Pipe, observe, words
from tests.server.test_live import OPTIONS, until


class Gate(FakeBridge):
    def __init__(self):
        self.received = []
        self.gate = asyncio.Event()
        self.gate.set()
        self.closed = []

    async def ticket(self, cid, note, error, counts):
        self.received.append((cid, note, error))
        await self.gate.wait()

    async def finish(self, text, counts):
        self.closed.append(text)


class Receipts(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.segments = []
        self.gate = Gate()

        @asynccontextmanager
        async def bridge(settings, instruction):
            self.segments.append(instruction)
            yield self.gate

        self.engine = MockEngine()
        self.memory = History(SCOPE, self.engine, OPTIONS)
        actions = Desktop(SCOPE, protocol=Structured())
        self.h = LiveHarness(GRANT, self.engine.capabilities, actions, self.memory,
                             bridge_factory=bridge)
        self.session = self.engine.session()
        self.source = Pipe()
        self.public = []
        self.task = asyncio.create_task(self.consume())
        self.source.send(observe(10, words(1, "open", "draft")))
        self.first = await self.engine.started.get()

    async def consume(self):
        async for event in self.h.run(self.session, self.source()):
            self.public.append(event)

    async def asyncTearDown(self):
        self.gate.gate.set()
        if not self.task.done():
            await self.h.control(Control(SCOPE, 2, "revoke"))
        if not getattr(self, "expected_error", False):
            await asyncio.wait_for(self.task, 2)

    async def fails(self, pattern):
        with self.assertRaises(ExceptionGroup) as caught:
            await asyncio.wait_for(self.task, 2)
        self.expected_error = True
        self.assertRegex(str(caught.exception.exceptions[0]), pattern)
        self.assertIsNone(self.h.history)
        self.assertEqual(self.h.tool_results, ())
        self.assertTrue(self.engine.started.queue.empty())
        self.assertTrue(self.h.commands.empty())

    async def test_two_actions_and_midturn_observation_while_cli_is_blocked(self):
        self.gate.gate.clear()
        self.first.emit(0)
        _, first = await asyncio.wait_for(self.h.commands.get(), 2)
        await until(lambda: len(self.gate.received) == 1)
        self.first.emit(0, "b")
        _, second = await asyncio.wait_for(self.h.commands.get(), 2)
        self.assertNotEqual(first.action_id, second.action_id)
        self.source.send(observe(11))
        feedback, _, _ = await self.first.added.get()
        self.assertEqual(feedback.count("click pending"), 2)
        self.first.settle()
        self.first.end()
        await until(lambda: self.h.turn is None)
        self.source.send(observe(12), observe(13))
        await until(lambda: self.h.inbox.high == 13)
        self.assertFalse(self.h.results)
        self.assertEqual(len(self.gate.received), 1)
        self.gate.gate.set()
        resumed = await self.engine.started.get()
        self.assertEqual((resumed.mode, resumed.seq), ("resume", 13))
        ids = tuple(r["tool_call_id"] for r in self.session.received)
        self.assertEqual(ids, self.first.result.committed_calls)
        self.assertEqual([r["content"] for r in self.session.received], ["", ""])
        self.assertEqual([r[0] for r in self.gate.received], list(ids))
        self.assertTrue(self.h.commands.empty())

    async def test_expired_prefix_uses_original_tool_arguments_not_transformed_pixels(self):
        self.first.emit(0)
        await asyncio.wait_for(self.h.commands.get(), 2)
        self.first.end()
        await until(lambda: bool(self.h.results))
        with patch.object(self.session, "resume", side_effect=HistoryUnavailable()):
            self.source.send(observe(11))
            second = await self.engine.started.get()
        self.assertEqual(second.mode, "turn")
        _, user, answer, result, update = second.messages
        call, = answer["tool_calls"]
        self.assertEqual(call["id"], result["tool_call_id"])
        self.assertEqual(json.loads(call["function"]["arguments"]), {"x": 10, "y": 20})
        self.assertEqual(result["content"], "")
        self.assertEqual([i.seq for i in second.images], [10, 11])
        self.assertTrue(self.h.commands.empty())

    async def test_bad_tool_results_never_trigger_a_fallback_turn(self):
        self.first.end()
        await until(lambda: bool(self.h.results))
        with patch.object(self.session, "resume", side_effect=ValueError("bad result")):
            self.source.send(observe(11))
            await self.fails("bad result")

    async def test_failed_resume_consumes_ticket_and_tool_result_together(self):
        self.first.emit(0)
        await asyncio.wait_for(self.h.commands.get(), 2)
        self.first.end()
        await until(lambda: bool(self.h.results))
        self.assertIsNotNone(self.h.history)
        self.assertEqual(len(self.h.tool_results), 1)
        with patch.object(self.session, "resume", side_effect=ValueError("resume rejected")):
            self.source.send(observe(11))
            await self.fails("resume rejected")
        self.assertEqual(len(self.gate.received), 1)

    async def test_bad_cli_receipt_prevents_success_not_the_early_action(self):
        with patch.object(self.gate, "ticket", side_effect=ValueError("bad ticket")):
            event = self.first.emit(0)
            await asyncio.wait_for(self.h.commands.get(), 2)
            self.first.end()
            await self.fails("bad ticket")
        self.assertFalse(any(isinstance(e, Finished) for e in self.public))
        self.assertFalse(self.h.results)
        self.assertEqual(self.h.failures[-1].published, (event.call_id,))
        self.assertEqual(self.h.failures[-1].stage, "receipts")

    async def test_conflicting_commit_does_not_issue_a_second_action(self):
        event = self.first.emit(0)
        await asyncio.wait_for(self.h.commands.get(), 2)
        self.first.public.send(replace(event, arguments_json='{"x":45,"y":2}'))
        await self.fails("conflicting committed tool")
        self.assertEqual(self.h.failures[-1].stage, "generation")

    async def test_markers_close_a_segment_only_and_pending_final_survives(self):
        for index, marker in enumerate(("DONE", "FAIL", "INFEASIBLE")):
            turn = self.first
            turn.content(0, "Report\n[TA")
            turn.content(0, "SK=" + marker + "]")
            turn.end()
            await until(lambda: len(self.gate.closed) > index)
            self.assertEqual(self.h.terminals[-1].marker, marker)
            self.assertEqual(self.h.terminals[-1].status, "DONE" if not index else "FAIL")
            _, caption = await asyncio.wait_for(self.h.commands.get(), 2)
            self.assertEqual(json.loads(caption.payload_json)["text"], "Report")
            self.assertTrue(self.h.commands.empty())
            self.source.send(observe(index + 11, words(2, "late final", uid=str(index))))
            self.first = await self.engine.started.get()
            self.assertEqual(self.first.mode, "resume")
            self.assertIn("late final", self.first.messages[0])
            self.assertIn("previous task ended", self.first.messages[0])
            self.assertFalse(self.h.revoked)
            self.assertEqual(len(self.segments), index + 2)

    async def test_tool_turn_marker_is_not_a_task_terminal(self):
        self.first.emit(0)
        self.first.content(0, "[TASK=DONE]")
        self.first.end()
        await until(lambda: bool(self.h.results))
        self.assertFalse(self.h.terminals)
        self.assertEqual(self.segments, [self.h.task])
        self.assertNotEqual(self.segments[0], self.memory.instruction)
        self.assertEqual(public_caption("ok\n[TASK=FAIL]\n"), "ok")
        self.assertEqual(public_caption("private <think>"), "")
        self.assertEqual(public_caption("a" * 3000), "a" * 2047 + "…")

    async def test_missing_call_is_an_observation_note_and_never_a_fabricated_tool(self):
        self.first.content(0, "Just a report")
        self.first.end()
        await until(lambda: bool(self.h.results))
        self.assertEqual(self.first.result.committed_calls, ())
        self.assertFalse(self.session.active)
        self.assertTrue(self.engine.started.queue.empty())
        self.assertEqual(len(self.gate.received), 1)
        cid, note, error = self.gate.received[0]
        self.assertTrue(error)
        self.assertIn("missing tool call", note)
        self.assertEqual([entry.role for entry in self.memory.entries], ["user", "assistant"])
        _, caption = await asyncio.wait_for(self.h.commands.get(), 2)
        self.assertEqual(caption.kind, "caption")
        self.assertTrue(self.h.commands.empty())
        self.source.send(observe(11))
        second = await self.engine.started.get()
        self.assertEqual(self.session.received, ())
        self.assertEqual(second.messages[0].count(note), 1)
        self.assertNotIn(cid, second.messages[0])
        self.source.send(observe(12))
        self.assertNotIn(note, (await second.added.get())[0])

    async def test_late_update_cannot_mask_terminal_or_drop_pending_speech(self):
        self.source.send(observe(11, words(2, "final speech")))
        await self.first.added.get()
        self.first.content(0, "[TASK=DONE]")
        self.first.end(disposition="not_applied")
        second = await self.engine.started.get()
        self.assertEqual(self.h.terminals[-1].status, "DONE")
        self.assertEqual(second.messages[0].count("final speech"), 1)
        self.assertEqual(self.gate.received, [])
        self.assertEqual(second.seq, 11)

    async def test_content_fragments_join_once_without_repeating_the_prefix(self):
        for chunk in ("Report", " for", " 你", "\n[TA", "SK=DONE]", "\n"):
            self.first.content(0, chunk)
        self.first.end()
        await until(lambda: bool(self.gate.closed))
        chunks = []
        while not self.h.commands.empty():
            _, caption = await self.h.commands.get()
            chunks.append(json.loads(caption.payload_json)["text"])
        self.assertEqual("".join(chunks), "Report for 你")
