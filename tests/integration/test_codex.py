"""Opt in to a real CLI using an explicit executable. No external model or device."""

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from inference.api import ToolFragment
from server.codex.bridge import Exchange, declarations, text_result, verify
from server.codex.session import SessionAgent, open_bridge, usage
from server.codex.transport import CLI


class ContractTests(unittest.TestCase):
    def test_local_catalog_uses_byte_limit_and_never_expands_the_context(self):
        with TemporaryDirectory() as tmp:
            cli = CLI().with_catalog(Path(tmp))
            model, = json.loads(cli.catalog.read_text(encoding="utf8"))["models"]
        self.assertEqual(model["truncation_policy"], {"mode": "bytes", "limit": 10_000})
        self.assertEqual(model["context_window"], 1_048_576)
        self.assertEqual(model["auto_compact_token_limit"], 850_000)

    def test_mismatches_are_not_assumed_successful(self):
        records = [Exchange("first", "desktop", {"ticket": "one"}, "-", False),
                   Exchange("second", "desktop", {"ticket": "two"}, "Rejected", True)]
        items = []
        for record in records:
            items += [dict(type="function_call", name="desktop", namespace="mcp__skydivelight", call_id=record.call_id,
                           arguments=json.dumps(record.arguments)),
                      dict(type="function_call_output", call_id=record.call_id, output=record.result)]
        verify(items, records)
        for bad in (items[:-1], items + items[:2], items[2:] + items[:2],
                    items + [{"type": "custom_tool_call"}]):
            with self.assertRaises(ValueError):
                verify(bad, records)
        for index, key, value in [(0, "arguments", "{}"), (0, "name", "exec_command"),
                                  (0, "namespace", "unrelated"),
                                  (1, "output", "success"), (3, "call_id", "first")]:
            bad = deepcopy(items)
            bad[index][key] = value
            with self.assertRaises(ValueError):
                verify(bad, records)

    def test_no_fallback_to_local_shell_or_fabricated_plan(self):
        with self.assertRaises(ValueError):
            declarations([{"name": "exec_command", "type": "function"},
                          {"name": "mcp__skydivelight__desktop", "type": "function"}])
        with self.assertRaises(ValueError):
            text_result([{"type": "input_image"}], False)

    def test_timed_receipt_does_not_lose_its_status(self):
        value = 'Wall time: 0.1 seconds\nOutput:\n[{"type":"text","text":"-"}]'
        self.assertEqual(text_result(value, False), "-")
        with self.assertRaises(ValueError):
            text_result('{"isError":true,"content":[]}', False)

    def test_native_plan_schema_keeps_cli_strictness(self):
        plan = {"type": "function", "name": "update_plan", "strict": True,
                "description": "Native", "parameters": {"properties": {"plan": {}}}}
        ticket = {"name": "mcp__skydivelight__desktop", "type": "function"}
        tool, _ = declarations([plan, ticket])
        self.assertIs(tool["function"]["strict"], True)
        plan["parameters"]["properties"].clear()
        self.assertIn("plan", tool["function"]["parameters"]["properties"])
        with self.assertRaises(ValueError):
            declarations([plan, ticket])


@unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for isolated CLI")
class NativeTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_cli_segment_retains_model_and_tool_receipts(self):
        from server.actions.desktop import Desktop
        from tests.standalone_tools import Structured
        from server.harness.live import LiveHarness
        from server.memory.history import History
        from tests.server.fakes import GRANT, SCOPE, MockEngine, Pipe, observe
        from tests.server.test_live import OPTIONS

        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15,
                  context_window=32768, auto_compact_token_limit=27000)
        engine = MockEngine("deepseek")
        live = LiveHarness(GRANT, engine.capabilities, Desktop(SCOPE, protocol=Structured()),
                           History(SCOPE, engine, OPTIONS), cli=cli)
        source = Pipe()
        session = engine.session(OPTIONS)

        async def consume():
            async for _ in live.run(session, source()):
                pass

        async with asyncio.timeout(35), asyncio.TaskGroup() as group:
            group.create_task(consume())
            agents = []
            for i, size in enumerate((26900, 27001, 28500, 30000), 1):
                source.send(observe(i))
                turn = await engine.started.get()
                self.assertIs(turn.session, session)
                agents.append(live.agent)
                turn.emit(0, f"click_{i}")
                await live.commands.get()
                turn.end(context_tokens=size)
            source.send(None)
        self.assertIs(agents[0], agents[1])
        self.assertIsNot(agents[1], agents[2])
        self.assertIs(agents[2], agents[3])
        self.assertEqual([len(a.bridge.exchanges) for a in (agents[1], agents[2])], [2, 2])
        self.assertEqual(live.agent.context_base, 27001)
        self.assertEqual(len(live.agent.used), 4)
        self.assertTrue(live.commands.empty())

    async def test_long_usage_retains_native_tools_and_ticket_order(self):
        settings = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        async with open_bridge(settings, "Synthetic long conversation.") as bridge:
            for size in (400000, 524288, 786432, 840000):
                await bridge.ticket(f"receipt_{size}", "-", False, usage(size, 130))
            self.assertEqual(len(bridge.exchanges), 4)
            await bridge.finish("Finished.", usage())

    async def test_revoke_at_first_cleanup_await_releases_pending_response(self):
        settings = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        entered = asyncio.Event()

        async def segment():
            async with open_bridge(settings, "Observe a synthetic screen.") as bridge:
                self.provider = bridge.provider
                self.assertTrue(self.provider.connections)
                entered.set()
                asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)

        task = asyncio.create_task(segment())
        async with asyncio.timeout(20):
            await entered.wait()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(self.provider.exited.done())
        self.assertFalse(self.provider.connections)

    async def test_three_cli_rotations_only_restore_accepted_plan(self):
        from server.codex.session import Standby
        settings = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        steps = {"plan": [{"step": "核对发票", "status": "in_progress"}]}
        async with open_bridge(settings, "Start a plan.") as bridge:
            initial = SessionAgent(bridge)
            initial.publish(ToolFragment("start", 0, 10, "initial", "update_plan", "commit", 0,
                                         arguments_json=json.dumps(steps)))
            initial.publish(ToolFragment("start", 0, 10, "prior_click", "js", "commit", 0,
                                         arguments_json=json.dumps({"code": "click(1,1)"})))
            await initial.settle(None)
            self.assertIsNotNone(initial.plan)
            await bridge.finish("First segment.", usage())
        prior = initial
        for _ in range(3):
            warm = Standby(open_bridge, settings, "Synthetic plan continuity.")
            try:
                current = await warm.prepare(prior)
                self.assertEqual(current.plan, initial.plan)
                self.assertIn("prior_click", current.used)
                self.assertEqual(len(current.bridge.exchanges), 1)
                self.assertEqual(current.bridge.exchanges[0].arguments, steps)
                self.assertFalse(current.calls)
                self.assertLessEqual(len(json.dumps(current.bridge.pending.data)), 100000)
                await current.bridge.finish("Done.", usage())
                prior = current
            finally:
                await warm.close()

    async def test_plan_ticket_and_rejection(self):
        settings = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        async with open_bridge(settings, "Check the synthetic schedule.") as bridge:
            agent = SessionAgent(bridge)
            steps = {"plan": [{"step": "check", "status": "in_progress"}]}
            for i, (name, args, error) in enumerate([
                    ("update_plan", steps, None),
                    ("js", {"code": "key('Left')"}, None),
                    ("js", {"code": "key('F10')"}, "Rejected")]):
                agent.publish(ToolFragment("test", 0, 22, f"test/{i}", name, "commit", 0,
                                           arguments_json=json.dumps(args)), error)
            receipts = await agent.settle(None)
            self.assertEqual([r.text for r in receipts], ["Plan updated", "", "Rejected"])
            self.assertEqual([r.tool.call_id for r in receipts], ["test/0", "test/1", "test/2"])
            self.assertEqual(len(bridge.exchanges), 4)
            for exchange in bridge.exchanges[1:]:
                self.assertEqual(set(exchange.arguments), {"ticket"})
            await bridge.finish("Finished.", usage())
