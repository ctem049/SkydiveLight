"""Regression cases spanning the program compiler, grant ledger and device worker."""
import asyncio
from dataclasses import replace
from itertools import count
from threading import Event
import unittest

from client.input import InputExecutor
from server.actions.desktop import Desktop
from shared.events import Action, Overlay
from shared.protocol.desktop import DesktopProfile
from shared.wire import decode, encode
from tests.server.fakes import frame_clock, GRANT, SCOPE, view
from tests.server.test_actions import command
from tests.server.test_live import EXTENDED, Run, until
from tests.windows_input.test_executor import SCREEN
from tests.windows_input.test_stream_recovery import RejectB
from .test_timed_actions import PROFILE, TIMED, commands, fragment


class Ownership(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        self.device = RejectB()
        self.target = InputExecutor(GRANT, self.device, clock=frame_clock(), options=TIMED)
        self.addAsyncCleanup(self.target.aclose)
        self.out = self.target.receipts()
        self.ids = count()
        for seq in (10, 11):
            self.target.bind(view(seq).source, SCREEN)

    def submit(self, code, seq=10):
        event = replace(fragment(code, str(next(self.ids))), frame_seq=seq)
        for part in self.desk.routes(event, view(seq), GRANT):
            for item in self.desk.plan(part, view(seq), GRANT, 0):
                if isinstance(item, Action):
                    self.target.submit(decode(encode(item)))

    async def read(self):
        result = await asyncio.wait_for(anext(self.out), 1)
        self.desk.record(result)
        return result

    async def test_overlay_does_not_split_failure_dependency(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run = Run(self, model, protocol=None, profile=PROFILE)
                turn = await run.start()
                program = fragment("type('ab'); say('OK'); key('enter')")
                turn.emit(0, "a", "js", args=program.arguments_json)
                turn.end()
                await until(lambda: bool(run.h.results))
                messages = []
                while not run.h.commands.empty():
                    messages.append(await run.command())
                self.assertEqual(sum(isinstance(x, Overlay) for x in messages), 1)
                self.assertEqual(sum(isinstance(x, Action) for x in messages), 1)
                self.assertEqual(len(run.h.tool_results), 1)
                device = RejectB()
                target = InputExecutor(GRANT, device, clock=frame_clock(), options=TIMED)
                self.addAsyncCleanup(target.aclose)
                target.bind(view(10).source, SCREEN)
                target.submit(decode(encode(next(x for x in messages if isinstance(x, Action)))))
                result = await asyncio.wait_for(anext(target.receipts()), 1)
                self.assertEqual((result.status, result.total), ("partial", 2))
                self.assertEqual(device.events, [("text", "a")])

    async def test_preflight_invalid_suffix_before_fresh_prefix(self):
        run = Run(self, protocol=None, profile=PROFILE)
        turn = await run.start()
        program = fragment("type('a');say('OK');key('ctrl+alt+t')")
        turn.emit(0, "a", "js", args=program.arguments_json)
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertIn("Rejected", run.h.tool_results[0]["content"])
        self.assertTrue(run.h.commands.empty())

    async def test_cleanup_and_reacquire(self):
        self.submit("down('ctrl')")
        self.assertEqual((await self.read()).status, "completed")
        self.submit("type('ab');up('ctrl')")
        self.assertTrue((await self.read()).holds_cleared)
        self.assertFalse(self.target.held or self.desk.held)
        self.submit("down('ctrl')")
        self.assertEqual((await self.read()).status, "completed")
        self.assertEqual(self.target.held, {"Control_L"})

    async def test_gap_is_not_a_revoke(self):
        self.submit("down('left')")
        await self.read()
        self.submit("down('up')", 11)
        await self.read()
        self.target.video_gap(10)
        self.desk.video_gap(10)
        await until(lambda: "Left" not in self.target.held)
        self.assertEqual(self.target.held, {"Up"})
        self.assertEqual(set(self.desk.held), {("key", "Up")})

    async def test_release_preempts_timer_even_behind_text(self):
        self.submit("key('w',3000)")
        await until(lambda: "w" in self.target.held)
        self.submit("type('a')")
        self.submit("up('w')")
        results = [await self.read() for _ in range(3)]
        self.assertEqual([r.status for r in results], ["partial", "completed", "completed"])
        self.assertEqual(self.device.events, [("down", "w"), ("up", "w"), ("text", "a")])
        self.assertNotIn("1 not sent", self.desk.feedback(view(11)))

    async def test_partial_tap_does_not_mean_unsent(self):
        self.submit("key('w',3000)")
        await until(lambda: "w" in self.target.held)
        self.submit("up('w')")
        self.assertEqual((await self.read()).status, "partial")
        self.assertNotIn("1 not sent", self.desk.feedback(view(11)))
        self.assertEqual((await self.read()).status, "completed")

    async def test_mixed_order_offsets_and_two_literals(self):
        self.submit("key('left',40);type('a');key('Return',40,{at:0});type('c')")
        r = await self.read()
        self.assertEqual((r.status, r.confirmed, r.total), ("completed", 4, 4))
        self.assertEqual(self.device.events, [
            ("down", "Left"), ("up", "Left"), ("text", "a"),
            ("down", "Return"), ("up", "Return"), ("text", "c")])

    async def test_failure_after_motion_cleans_new_holds_only(self):
        self.submit("down('right')")
        await self.read()
        self.submit("down('left');type('ab');say('OK');key('return')")
        r = await self.read()
        self.assertEqual((r.status, r.confirmed, r.total), ("partial", 1, 3))
        self.assertEqual(self.device.events, [
            ("down", "Right"), ("down", "Left"), ("text", "a"), ("up", "Left")])
        self.assertEqual(self.target.held, {"Right"})
        self.assertEqual(set(self.desk.held), {("key", "Right")})

    async def test_streamed_failure_seals_all_tails(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            turn.emit(0, "a", "js", phase="delta", text="a", args=None, stream="type")
            head = await run.command()
            device = RejectB()
            target = InputExecutor(GRANT, device, clock=frame_clock(), options=TIMED)
            self.addAsyncCleanup(target.aclose)
            target.bind(view(10).source, SCREEN)
            target.submit(decode(encode(head)))
            await until(lambda: device.events)
            program = fragment("type('ab');say('OK');key('enter');type('c')")
            turn.emit(0, "a", "js", args=program.arguments_json, offset=1, stream="type")
            tail = await run.command()
            self.assertEqual((tail.action_id, tail.phase), (head.action_id, "commit"))
            target.submit(decode(encode(tail)))
            result = await asyncio.wait_for(anext(target.receipts()), 1)
            self.assertEqual((result.status, result.total), ("partial", 3))
            self.assertEqual(device.events, [("text", "a")])
            self.assertIsInstance(await run.command(), Overlay)
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertTrue(run.h.commands.empty())

    async def test_two_active_timers_survive_a_partial_gap(self):
        self.submit("key('left',3000)")
        self.submit("key('up',3000)", 11)
        await until(lambda: len(self.target.held) == 2)
        self.target.video_gap(10)
        self.assertEqual((await self.read()).status, "partial")
        self.assertEqual(self.target.held, {"Up"})
        self.submit("up('up')", 11)
        self.assertEqual((await self.read()).status, "partial")
        self.assertEqual((await self.read()).status, "completed")

    def test_only_allowed_examples_are_advertised(self):
        for inputs in (True, False):
            for overlay in (True, False):
                grant = replace(GRANT, input=inputs, overlay=overlay)
                tool, = self.desk.declarations(grant)
                description = tool["function"]["description"]
                self.assertIn("wait()", description)
                self.assertEqual("key(" in description, inputs)
                self.assertEqual("say(" in description, overlay)
                self.assertEqual("type(" in description, inputs)

    async def test_gap_during_target_check_does_not_cancel_fresh_press(self):
        self.submit("down('up')", 11)
        await self.read()
        checking, resume = Event(), Event()
        check = self.device.check

        def delayed(*args):
            checking.set()
            resume.wait(2)
            return check(*args)

        self.device.check = delayed
        self.submit("down('left')", 10)
        try:
            await until(checking.is_set)
            self.target.video_gap(10)
        finally:
            resume.set()
        self.assertEqual((await self.read()).status, "cancelled")
        self.assertEqual(self.target.held, {"Up"})
        self.assertEqual(self.device.events, [("down", "Up")])

    async def test_explicit_release_stops_repeats_of_current_motion(self):
        self.submit("key('w',2000,{repeat:3,interval:10})")
        await until(lambda: "w" in self.target.held)
        self.submit("up('w')")
        self.assertEqual((await self.read()).status, "partial")
        self.assertEqual((await self.read()).status, "completed")
        self.assertEqual(self.device.events, [("down", "w"), ("up", "w")])

    async def test_stream_disabled_preserves_committed_input(self):
        self.desk = Desktop(SCOPE, options=replace(EXTENDED, stream_type=False), profile=PROFILE)
        first = replace(fragment(""), phase="delta", text="a", arguments_json=None, stream="type")
        self.assertEqual(list(commands(self.desk, first)), [])
        tail = replace(fragment("type('ac');say('OK');key('enter')"), stream="type", offset=1)
        action, caption = commands(self.desk, tail)
        self.assertEqual((action.phase, caption.kind), ("single", "caption"))
        self.target.submit(decode(encode(action)))
        self.assertEqual((await self.read()).status, "completed")
        self.assertEqual(self.device.events, [
            ("text", "a"), ("text", "c"), ("down", "Return"), ("up", "Return")])

    async def test_observation_cut_never_fabricates_an_enter(self):
        first = replace(fragment(""), phase="delta", text="a", arguments_json=None, stream="type")
        begin, = commands(self.desk, first)
        self.target.submit(begin)
        await until(lambda: self.device.events)
        cut, = commands(self.desk, replace(first, phase="interrupted", offset=1, text=""))
        self.assertEqual((cut.phase, cut.action_id), ("cut", begin.action_id))
        self.target.submit(cut)
        self.assertEqual((await self.read()).status, "partial")
        self.assertIn("Do not repeat", self.desk.feedback(view(11)))
        self.assertEqual(self.device.events, [("text", "a")])


class CrossProduct(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_text_hold_and_revoke(self):
        for platform in ("windows", "macos"):
            for model in ("qwen4", "deepseek"):
                for dialect in ("short_js",):
                    with self.subTest(platform=platform, model=model, dialect=dialect):
                        await self.exercise(platform, model, dialect)

    async def exercise(self, platform, model, dialect):
        timed = dialect == "short_js"
        profile = DesktopProfile(platform, "desktop", dialect, timed)
        run = Run(self, model, protocol=None, profile=profile)
        device = RejectB()
        options = replace(TIMED, platform=platform, timeline=timed)
        target = InputExecutor(GRANT, device, clock=frame_clock(), options=options)
        self.addAsyncCleanup(target.aclose)
        target.bind(view(10).source, SCREEN)
        receipts = target.receipts()
        turn = await run.start()
        tool = "js"
        turn.emit(0, "a", tool, phase="delta", text="甲", args=None, stream="type")
        target.submit(decode(encode(await run.command())))
        await until(lambda: device.events)
        turn.emit(0, "a", tool, phase="interrupted", offset=1, args=None, stream="type")
        target.submit(decode(encode(await run.command())))
        cut = await asyncio.wait_for(anext(receipts), 1)
        self.assertEqual(cut.status, "partial")
        run.actions.record(cut)
        self.assertIn("Do not repeat", run.actions.feedback(view(10)))
        hold = fragment("down('left')")
        turn.emit(0, "b", tool, args=hold.arguments_json)
        target.submit(decode(encode(await run.command())))
        held = await asyncio.wait_for(anext(receipts), 1)
        self.assertEqual(held.status, "completed")
        run.actions.record(held)
        self.assertEqual(target.held, {"Left"})
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertEqual(len(run.h.tool_results), 1)
        self.assertTrue(run.h.commands.empty())
        await target.aclose()
        self.assertFalse(target.held)
        self.assertEqual(device.events, [("text", "甲"), ("down", "Left"), ("up", "Left")])
