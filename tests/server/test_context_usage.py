"""CLI context is a snapshot even when tool tickets precede final usage."""

import unittest
from dataclasses import replace
from unittest.mock import AsyncMock

from tests.server.test_live import Run, until


class ContextUsageTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_receipt_ledger_preserves_history_and_never_replays_input(self):
        run = Run(self, model="deepseek")
        run.h.sessions.cli = replace(run.h.sessions.cli, context_window=32768,
                                     auto_compact_token_limit=27000)
        first = await run.start()
        previous = run.h.agent
        previous.bridge.finish = AsyncMock()
        first.emit(0, "first")
        await run.command()
        first.end(context_tokens=26999)
        second = await run.start(11)
        self.assertIs(previous, run.h.agent)
        second.emit(0, "second")
        await run.command()
        second.end(context_tokens=27000)
        third = await run.start(12)
        self.assertIsNot(previous, run.h.agent)
        self.assertEqual(previous.used, run.h.agent.used)
        self.assertEqual(previous.bridge.finish.await_args.args[1]["total_tokens"], 27000)
        self.assertEqual(run.h.agent.account["total_tokens"], 0)
        self.assertIs(third.session, run.session)
        self.assertEqual(third.mode, "resume")
        self.assertTrue(run.h.commands.empty())
        # The error-ticket path must be guarded too.
        current = run.h.agent
        third.end(context_tokens=27001)
        await until(lambda: bool(run.h.next_note))
        self.assertIs(current, run.h.agent)
        self.assertEqual(current.context_base, 27000)
        self.assertTrue(run.h.commands.empty())
        fourth = await run.start(13)
        current.bridge.finish = AsyncMock()
        fourth.end(context_tokens=54000)
        await until(lambda: run.h.agent is not current)
        self.assertEqual(run.h.agent.context_base, 54000)
        self.assertEqual(current.bridge.finish.await_args.args[1]["total_tokens"], 27000)
        fifth = await run.start(14)
        fifth.end(context_tokens=8192)
        await until(lambda: run.h.agent.context_base == 0)
        self.assertTrue(run.h.commands.empty())

    async def after_early_call(self, model):
        run = Run(self, model=model)
        first = await run.start()
        bridge = run.h.agent.bridge
        bridge.ticket = AsyncMock()
        bridge.finish = AsyncMock()
        first.emit(0)
        await run.command()
        first.end(context_tokens=450_000)
        await until(lambda: len(run.h.results) == 1)
        bridge.ticket.assert_awaited_once()
        bridge.ticket.reset_mock()
        return run, bridge

    async def test_terminal_after_early_call_reports_latest_context(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run, bridge = await self.after_early_call(model)
                last = await run.start(11)
                last.content(0, "[TASK=DONE]")
                last.end(context_tokens=451_000)
                await until(lambda: bridge.finish.await_count == 1)
                bridge.finish.assert_awaited_once_with("[TASK=DONE]", {
                    "input_tokens": 450_999, "output_tokens": 1, "total_tokens": 451_000})
                bridge.ticket.assert_not_awaited()

    async def test_missing_call_after_context_shrinks_reports_smaller_snapshot(self):
        run, bridge = await self.after_early_call("qwen4")
        turn = await run.start(11)
        turn.end(context_tokens=8_192)
        await until(lambda: len(run.h.results) == 2)
        bridge.ticket.assert_awaited_once()
        self.assertEqual(bridge.ticket.await_args.args[-1],
                         {"input_tokens": 8_191, "output_tokens": 1, "total_tokens": 8_192})
        self.assertEqual(run.h.agent.account["total_tokens"], 0)

    async def test_early_exchanges_consume_pending_snapshot_once(self):
        run, bridge = await self.after_early_call("deepseek")
        turn = await run.start(11)
        turn.emit(0, "one")
        turn.emit(0, "two")
        await run.command()
        await run.command()
        turn.end(context_tokens=None)
        await until(lambda: len(run.h.results) == 2)
        self.assertEqual([call.args[-1]["total_tokens"] for call in bridge.ticket.await_args_list],
                         [450_000, 0])
        self.assertEqual(run.h.agent.account["total_tokens"], 0)
