"""Synthetic decoder, real Harness, no physical input or model service."""

import asyncio
from dataclasses import replace
import json
import unittest

from inference.models import Model
from tests.standalone_tools import Structured
from server.actions.short_js import ShortJS
from server.harness.failures import category, recoverable
from server.memory.history import pack
from server.observation.live import Cadence, Schedule
from shared.events import Control
from tests.engine.public_fixtures import wire
from tests.integration.model_stream import transport
from tests.integration.test_live_engine import Running
from tests.server.fakes import SCOPE, mock_bridge, observe, words
from tests.server.test_live import until


def unknown(backend):
    return "</think>" + "".join(wire(backend.model, name="undeclared", value="not logged"))


class TurnFaults(unittest.IsolatedAsyncioTestCase):
    async def test_standby_recovery_and_missing_tool_follow_the_active_language(self):
        for model in Model:
            with self.subTest(model=model):
                async with transport(model) as backend, asyncio.TaskGroup() as tasks:
                    run = Running(backend, None, ShortJS(), bridge_factory=mock_bridge)
                    run.harness.configure_observations(Schedule(Cadence(5)))
                    task = tasks.create_task(run.consume())
                    try:
                        run.source.send(observe(10))
                        backend.send(unknown(backend), "eos")
                        await until(lambda: bool(run.harness.results))
                        run.source.send(observe(11))
                        backend.send("</think>Plain reply", "eos")
                        await run.ends.get()
                        await until(lambda: len(run.harness.results) == 2)
                        run.source.send(observe(12))
                        backend.send("</think>Done\n[TASK=DONE]", "eos")
                        await run.ends.get()
                        self.assertEqual(len(backend.inputs), 3)
                        for item, expected in zip(backend.inputs, (
                            "No user speech yet", "Invalid tool call", "missing tool call or task status"
                        ), strict=True):
                            text = backend.tokenizer.decode(item.prompt["prompt_token_ids"],
                                                            skip_special_tokens=False)
                            self.assertIn(expected, text)
                            self.assertIn("wait() inside js", text)
                            self.assertNotIn("wait_for_observation()", text)
                        self.assertFalse(run.actions.pending)
                    finally:
                        if not task.done():
                            await run.harness.control(Control(SCOPE, 1, "revoke"))

    def test_unknown_detail_is_never_logged_or_treated_as_syntax(self):
        for message in ("user content", "nested tool: secret", "unknown", "nested tool "):
            self.assertEqual(category(ValueError(message)), "invalid_value")
        self.assertEqual(category(RuntimeError("nested tool")), "other")

    async def test_one_unpublished_format_error_recovers_on_new_image_without_replay(self):
        for model in Model:
            with self.subTest(model=model):
                async with transport(model) as backend:
                    run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
                    task = asyncio.create_task(run.consume())
                    try:
                        run.source.send(observe(10, words(1, "keep this request")))
                        backend.send(unknown(backend), "eos")
                        await until(lambda: run.harness.results or task.done())
                        if task.done():
                            await task
                        self.assertEqual(run.harness.results[-1].reason, "error")
                        self.assertTrue(run.ends.empty())
                        self.assertIsNone(run.harness.history)
                        self.assertEqual(len(backend.inputs), 1)
                        self.assertTrue(run.harness.commands.empty())
                        run.source.send(observe(11))
                        backend.send("</think>" + backend.click, "eos")
                        command = await run.command()
                        self.assertEqual(command.basis.frame.seq, 11)
                        self.assertEqual((await run.ends.get()).reason, "stop")
                        self.assertTrue(run.harness.commands.empty())
                        self.assertEqual(len(backend.inputs), 2)
                        text = backend.tokenizer.decode(backend.inputs[-1].prompt["prompt_token_ids"],
                                                        skip_special_tokens=False)
                        self.assertEqual(text.count("keep this request"), 1)
                        self.assertIn("Invalid tool call", text)
                        self.assertNotIn("not logged", text)
                    finally:
                        if not task.done():
                            await run.harness.control(Control(SCOPE, 1, "revoke"))
                        await task

    async def recover(self, run, task, count=1):
        async with asyncio.timeout(4):
            await until(lambda: len(run.harness.results) == count or task.done())
            if task.done():
                await task
        self.assertEqual(run.harness.results[-1].reason, "error")
        self.assertIsNone(run.harness.history)
        self.assertEqual(run.harness.tool_results, ())

    async def resume(self, run, backend, seq):
        run.source.send(observe(seq, words(2, "new instruction", uid="later")))
        backend.send("</think>" + backend.structured_wait(), "eos")
        async with asyncio.timeout(3):
            self.assertEqual((await run.ends.get()).reason, "stop")
        text = backend.tokenizer.decode(backend.inputs[-1].prompt["prompt_token_ids"],
                                        skip_special_tokens=False)
        self.assertIn("Invalid tool call", text)
        self.assertIn("new instruction", text)
        self.assertNotIn("not logged", text)
        self.assertTrue(run.harness.commands.empty())
        await run.harness.control(Control(SCOPE, 1, "revoke"))
        return text

    async def test_unmatched_ledger_or_frame_never_recovers(self):
        async with transport(Model.QWEN) as backend, asyncio.TaskGroup() as group:
            run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
            task = group.create_task(run.consume())
            run.source.send(observe(10))
            backend.send("</think>" + backend.click)
            await run.command()
            state = run.harness.state
            backend.send(unknown(backend), "eos")
            await self.recover(run, task)
            result = run.harness.results[-1]
            self.assertTrue(recoverable("tool_arguments", result, state))
            for kind in ("tool_review", "stream_prefix", "other", "tool_identity", "invalid_value"):
                self.assertFalse(recoverable(kind, result, state))
            row, = result.revisions
            for invalid in (replace(result, committed_calls=()), replace(result, interrupted_calls=("other",)),
                            replace(result, reason="cancelled"), replace(result, history=object()),
                            replace(result, revisions=(replace(row, frame_seq=11),)),
                            replace(result, revisions=(replace(row, first_public_ns=None),)),
                            replace(result, revisions=(replace(row, progress=replace(row.progress, status="unconfirmed")),))):
                self.assertFalse(recoverable("tool_arguments", invalid, state))
            await run.harness.control(Control(SCOPE, 1, "revoke"))

    async def test_js_malformed_suffix_with_correction_uses_latest_frame(self):
        for model in Model:
            async with transport(model) as backend, asyncio.TaskGroup() as group:
                run = Running(backend, None, ShortJS(), bridge_factory=mock_bridge)
                run.harness.configure_observations(Schedule(Cadence(5)))
                task = group.create_task(run.consume())
                run.source.send(observe(10))
                valid = "".join(wire(model, name="js", field="code", value="click(10,20)"))
                backend.native_calls[valid] = ("js", {"code": "click(10,20)"})
                backend.send("</think>" + valid)
                sent = await run.command()
                backend.send(unknown(backend), "eos")
                await self.recover(run, task)
                run.source.send(observe(10))
                run.source.send(observe(None, words(1, "corrected objective")))
                await until(lambda: run.source.queue.empty())
                self.assertEqual(len(backend.inputs), 1)
                run.source.send(observe(11))
                wait = "".join(wire(model, name="js", field="code", value="wait()"))
                backend.native_calls[wait] = ("js", {"code": "wait()"})
                backend.send("</think>" + wait, "eos")
                end = await run.ends.get()
                self.assertEqual(end.revisions[0].frame_seq, 11)
                text = backend.tokenizer.decode(backend.inputs[-1].prompt["prompt_token_ids"],
                                                skip_special_tokens=False)
                self.assertIn("corrected objective", text)
                self.assertIn("Invalid tool call", text)
                self.assertIn(sent.action_id, run.actions.pending)
                self.assertTrue(run.harness.commands.empty())
                await run.harness.control(Control(SCOPE, 1, "revoke"))

    async def test_repeated_bad_turns_require_distinct_new_frames(self):
        async with transport(Model.QWEN) as backend, asyncio.TaskGroup() as group:
            run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
            task = group.create_task(run.consume())
            for i in range(2):
                run.source.send(observe(10+i))
                backend.send(unknown(backend), "eos")
                await self.recover(run, task, i+1)
                self.assertEqual(len(backend.inputs), i+1)
                self.assertTrue(run.harness.commands.empty())
            self.assertEqual(len(run.harness.failures), 2)
            await self.resume(run, backend, 12)

    async def test_checked_history_survives_bad_suffix_without_replaying_published_calls(self):
        for model in Model:
            for scene in ("overlay-wait", "three-inputs"):
                with self.subTest(model=model, scene=scene):
                    async with transport(model) as backend, asyncio.TaskGroup() as group:
                        run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
                        task = group.create_task(run.consume())
                        run.source.send(observe(10, words(1, "first instruction")))
                        if scene == "overlay-wait":
                            good = "".join(backend.literal("say", "hello", "")) + backend.structured_wait()
                            count = 2
                        else:
                            good = backend.click * 3
                            count = 3
                        backend.send("</think>" + good)
                        async with asyncio.timeout(3):
                            await until(lambda: len(run.harness.state.commits if run.harness.state else ()) == count)
                        for _ in range(1 if scene == "overlay-wait" else count):
                            await run.command()
                        # Both syntaxes have a syntactically complete envelope with duplicate fields.
                        bad = backend.click.replace('parameter=y>', 'parameter=x>').replace('name="y"', 'name="x"')
                        backend.send(bad, "eos")
                        await self.recover(run, task)
                        result = run.harness.results[-1]
                        self.assertEqual(result.committed_calls, run.harness.failures[-1].published)
                        messages, images = pack(run.history.entries)
                        self.assertEqual([x.seq for x in images], [10])
                        self.assertEqual([r["tool_call_id"] for r in messages if r["role"] == "tool"],
                                         list(result.committed_calls))
                        self.assertEqual(len(result.committed_calls), count)
                        self.assertEqual(len(backend.inputs), 1)
                        text = await self.resume(run, backend, 11)
                        self.assertIn("Do not repeat submitted actions", text)
                        self.assertEqual(text.count("first instruction"), 1)

    async def test_prior_device_action_remains_in_flight_during_recovery(self):
        async with transport(Model.QWEN) as backend, asyncio.TaskGroup() as group:
            run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
            task = group.create_task(run.consume())
            run.source.send(observe(10))
            backend.send("</think>" + backend.click, "eos")
            command = await run.command()
            await run.ends.get()
            run.source.send(observe(11))
            backend.send(unknown(backend), "eos")
            await self.recover(run, task, 2)
            self.assertIn(command.action_id, run.actions.pending)
            self.assertTrue(run.harness.commands.empty())
            await self.resume(run, backend, 12)

    async def test_unterminated_stream_is_sealed_once_before_recovery(self):
        for name in ("type", "say"):
            async with transport(Model.QWEN) as backend, asyncio.TaskGroup() as group:
                run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
                task = group.create_task(run.consume())
                run.source.send(observe(10))
                start, _ = backend.literal(name, "first", "second")
                backend.send("</think>" + start)
                sent = await run.command()
                backend.send("<tool_call>", "eos")
                await self.recover(run, task)
                self.assertFalse(run.harness.failures[0].published)
                _, event = await run.harness.commands.get()
                if name == "type":
                    self.assertEqual((event.phase, event.arguments_json), ("cut", "{}"))
                else:
                    caption = json.loads(event.payload_json)
                    self.assertEqual((caption["phase"], caption["snapshot"]), ("cancel", ""))
                self.assertEqual(event.basis, sent.basis)
                self.assertTrue(run.harness.commands.empty())
                text = await self.resume(run, backend, 11)
                self.assertIn("A stream was interrupted", text)
