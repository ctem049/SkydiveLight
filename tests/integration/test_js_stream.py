"""Closed statements through both native envelopes, the Harness and a recording device."""
import asyncio
from dataclasses import replace
import unittest

from client.input import InputExecutor, Refused
from client.input.contract import Binding, InputLimits, decode as bind
from client.input.queue import InputQueue
from client.input.runner import Runner
from client.input.scheduler import Scheduler
from client.input.stream import fingerprint
from inference.api import StreamPolicy
from inference.models import Model
from inference.models.output import Output
from server.actions.desktop import Desktop
from shared.events import FollowingAction
from shared.wire import decode, encode
from tests.engine.public_fixtures import reader, tokens, wire
from tests.engine.test_output import batch
from tests.server.fakes import frame_clock, GRANT, SCOPE, view
from tests.server.test_live import EXTENDED, Run, until
from tests.windows_input.fakes import Device
from .test_timed_actions import PROFILE, SCREEN, TIMED, commands, fragment


def part(text, offset=0):
    return replace(fragment(""), phase="delta", stream="action", offset=offset, text=text,
                   arguments_json=None)


def parser(model, code, policy=StreamPolicy()):
    native = "js", {"code": code}
    engine = Output(reader(model, streams=policy), {"js"}, lambda _: native,
                    parse_all=lambda _: [native])
    head, tail = wire(model, "js", "code", "")
    assert not engine.feed(batch([99, *tokens(head)]))
    return engine, tail


class Boundaries(unittest.TestCase):
    def test_scheduler_consumes_only_the_admitted_program_and_completes_once(self):
        from tests.windows_input.test_stream import click
        from client.input.runner import Job
        from client.input.stream import Work

        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        target = Device()
        wall = 0

        def clock():
            return wall

        runner = Runner(target, TIMED, lambda *_: None, lambda *_: None, clock=clock)
        binding = Binding.make(view(10).source, SCREEN)
        done = []

        def complete(work, result):
            # Device permission is scoped to physical execution, never receipt delivery.
            self.assertIsNone(runner.job)
            done.append(result)

        scheduler = Scheduler(runner, complete, clock=clock)

        def submit(action):
            steps = bind(action, binding, TIMED)
            scheduler.submit(Work(Job(action, binding, steps, 0)))

        ordinary = click(51)
        submit(ordinary)
        self.assertEqual([(r.action_id, r.status) for r in done], [(ordinary.action_id, "completed")])
        timed, = commands(desk, fragment("key('x',120)"))
        submit(timed)
        scheduler.poll()
        self.assertEqual(len(done), 1)
        wall = 200_000_000
        scheduler.poll()
        scheduler.cancel("test cleanup")
        self.assertEqual([(r.action_id, r.status) for r in done],
                         [(ordinary.action_id, "completed"), (timed.action_id, "completed")])
        self.assertEqual(target.events, [("down", 1), ("up", 1), ("down", "x"), ("up", "x")])
        self.assertFalse(runner.pressed or scheduler.jobs or scheduler.queue)

    def test_relative_timing_early_late_and_after_first_completion(self):
        for arrival in (100, 500, 1300):
            desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
            queue = InputQueue(InputLimits())
            device = Device()
            now = 0
            clock = lambda: now
            runner = Runner(device, TIMED, lambda *_: None, lambda *_: None, clock=clock)
            def finish(work, result):
                queue.retire(work, result)
                desk.record(decode(encode(result)))

            scheduler = Scheduler(runner, finish, clock=clock)
            binding = Binding.make(view(10).source, SCREEN)
            source = ""

            def admit(text):
                nonlocal source
                action, = commands(desk, part(text, len(source)))
                source += text
                work, reason = queue.enqueue(action, fingerprint(action), binding, 0,
                                             bind(action, binding, TIMED), 0, now=now, presses={})
                self.assertIsNone(reason)
                return work

            def start(work):
                self.assertIs(queue.take(scheduler, runner.pressed), work)
                scheduler.submit(work)

            start(admit("key('w',1200)"))
            scheduler.poll()
            if arrival > 1200:
                now = 1200_000_000
                scheduler.poll()
            now = arrival * 1_000_000
            start(admit(";key('space',150,{at:300})"))
            jump = sorted(s.due // 1_000_000 for s in scheduler.queue if s.args == ("space",))
            self.assertEqual(jump, [max(300, arrival), max(300, arrival) + 150])
            next_input = admit(";key('a')")
            while scheduler.queue:
                self.assertIsNone(queue.take(scheduler, runner.pressed))
                now = scheduler.queue[0].due
                scheduler.poll()
            start(next_input)
            self.assertEqual(now // 1_000_000, max(1200, arrival + 150))
            feedback = desk.feedback(view(11))
            if arrival > 300:
                self.assertIn(f"admitted {arrival - 300:.1f} ms late", feedback)
            else:
                self.assertNotIn("ms late", feedback)

    def test_byte_splits_and_native_reconciliation(self):
        calls = ["click(10,12)", ";say('括号 ) ; \\'(')",
                 "\ngroup(() => {key('w',250);key('space',50,{at:30});})", ";move(40,50)"]
        for model in Model:
            engine, tail = parser(model, "".join(calls))
            offset = 0
            for call in calls:
                for token in tokens(call)[:-1]:
                    self.assertFalse(engine.feed(batch([token])))
                event, = engine.feed(batch([tokens(call)[-1]]))
                self.assertEqual((event.call_id, event.phase, event.stream, event.offset, event.text),
                                 ("req/0", "delta", "action", offset, call))
                offset += len(call)
            final, = engine.feed(batch(tokens(tail), finish="stop"))
            self.assertEqual((final.call_id, final.phase, final.offset), ("req/0", "commit", offset))
            engine.reconcile("req", [final])

    def test_cut_group_and_no_early_standalone(self):
        for model in Model:
            for code in ("wait()", "release()", "group(() => {key('x');", "click(10,2"):
                engine, _ = parser(model, code)
                self.assertFalse(engine.feed(batch(tokens(code), cut="discarded")))
            engine, _ = parser(model, "")
            first, cut = engine.feed(batch(tokens("click(3,4);group(() => {key('x');"), cut="discarded"))
            self.assertEqual((first.text, cut.phase, cut.call_id), ("click(3,4)", "interrupted", first.call_id))

    def test_disabling_statements_and_rejecting_changed_final(self):
        for model in Model:
            engine, tail = parser(model, "key('x')", StreamPolicy(kinds=("say", "type")))
            self.assertFalse(engine.feed(batch(tokens("key('x')"))))
            final, = engine.feed(batch(tokens(tail)))
            self.assertIsNone(final.stream)
            engine, tail = parser(model, "key('y')")
            engine.feed(batch(tokens("key('x')")))
            with self.assertRaisesRegex(ValueError, "prefix changed"):
                engine.feed(batch(tokens(tail)))

    def test_speculative_tail_in_same_batch_as_native_close(self):
        for model in Model:
            code = "key('x');click(3,4);key('q')"
            engine, tail = parser(model, code)
            engine.feed(batch(tokens("key('x')")))
            second, third, final = engine.feed(batch(tokens(";click(3,4);key('q')" + tail)))
            self.assertEqual((second.text, third.text), (";click(3,4)", ";key('q')"))
            self.assertEqual((final.offset, final.phase), (len(code), "commit"))
            engine.reconcile("req", [final])

    def test_separator_limits_and_duplicates_across_deltas(self):
        for bad in (part("key('x')"), part("key('y')", 8), part(";wait(1)", 8),
                    part(";key('a');key('b')", 8), part(";release()", 8)):
            desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
            list(commands(desk, part("key('x')")))
            with self.assertRaises(ValueError):
                list(commands(desk, bad))
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        source = ""
        for i in range(48):
            call = (";" if i else "") + "key('x')"
            list(commands(desk, part(call, len(source))))
            source += call
        with self.assertRaises(ValueError):
            list(commands(desk, part(";key('z')", len(source))))

    def test_atomic_validation(self):
        for code in ("group(() => {})", "group(key('x'))", "group(() => {wait()})",
                     "group(() => {type('ab')})", "group(() => {key('a');key('F8')})",
                     "group(() => {group(() => {key('y')})})", "group(() => {release()})",
                     "group(() => {key('a'); bad(2)})", "group(() => {" + "key('x');" * 49 + "})"):
            desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
            with self.subTest(code=code), self.assertRaises(ValueError):
                list(commands(desk, part(code)))
            self.assertFalse(desk.pending)
        off = Desktop(SCOPE, options=EXTENDED, profile=replace(PROFILE, timeline=False))
        self.assertNotIn("group(", off.declarations(GRANT)[0]["function"]["description"])
        with self.assertRaises(ValueError):
            list(commands(off, fragment("group(() => {key('x')})")))


class OrderedActions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        self.device = Device()
        self.target = InputExecutor(GRANT, self.device, clock=frame_clock(), options=TIMED)
        self.addAsyncCleanup(self.target.aclose)
        self.target.bind(view(10).source, SCREEN)
        self.out = self.target.receipts()

    def send(self, event):
        actions = list(commands(self.desk, event))
        for item in actions:
            self.desk.dispatched(item)
            self.target.submit(decode(encode(item)))
        return actions

    async def result(self):
        r = await asyncio.wait_for(anext(self.out), 2)
        self.desk.record(r)
        return r.status

    async def test_trailing_wait_in_both_envelopes_exactly_once(self):
        for model in Model:
            for streaming in (False, True):
                with self.subTest(model=model, streaming=streaming):
                    self.desk.finish("req")
                    self.device.events.clear()
                    code = "click(10,12); wait()"
                    engine, tail = parser(model, code)
                    events = []
                    if streaming:
                        events.extend(engine.feed(batch(tokens(code))))
                        self.assertEqual([e.text for e in events], ["click(10,12)", "; wait()"])
                    events.extend(engine.feed(batch(tokens(("" if streaming else code) + tail), finish="stop")))
                    actions = [a for event in events for a in self.send(event)]
                    self.assertEqual(len(actions), 1)
                    self.assertEqual(await self.result(), "completed")
                    self.assertEqual([e[0] for e in self.device.events], ["move", "down", "up"])
                    self.assertTrue(self.desk.sealed(events[-1]) if streaming else self.desk.accepted(events[-1]))
                    engine.reconcile("req", [events[-1]])

    async def test_trailing_wait_on_commit_or_delta_preserves_success_ticket(self):
        for model in ("qwen4", "deepseek"):
            for split in (False, True):
                run = Run(self, model, protocol=None, profile=PROFILE)
                turn = await run.start()
                first = "click(15,20)"
                suffix = "; wait()"
                turn.emit(0, "a", "js", phase="delta", args=None, text=first, stream="action")
                await run.command()
                if split:
                    turn.emit(0, "a", "js", phase="delta", args=None, text=suffix,
                              offset=len(first), stream="action")
                turn.emit(0, "a", "js", args=fragment(first + suffix).arguments_json, stream="action",
                          offset=len(first + suffix if split else first))
                turn.end()
                await until(lambda: bool(run.h.results))
                self.assertEqual([r["content"] for r in run.h.tool_results], [""])
                self.assertTrue(run.h.commands.empty())
                self.assertEqual(len(run.actions.pending), 1)
                await run.close()

    def test_no_extra_input_or_mutated_commit_after_trailing_wait(self):
        first = "key('a')"
        suffix = ";wait()"
        self.send(part(first))
        self.assertFalse(self.send(part(suffix, len(first))))
        with self.assertRaisesRegex(ValueError, "must be last"):
            self.send(part(";key('b')", len(first + suffix)))
        with self.assertRaisesRegex(ValueError, "altered program"):
            self.send(replace(fragment(first + ";key('b')"), stream="action", offset=len(first + suffix)))

    async def test_type_seal_key_and_no_replay(self):
        for model in Model:
            self.desk.finish("req")
            self.device.events.clear()
            engine, tail = parser(model, "type('ab');key('Return')")
            begin, = self.send(engine.feed(batch(tokens("type('a")))[0])
            await until(lambda: bool(self.device.events))
            seal, = self.send(engine.feed(batch(tokens("b')")))[0])
            self.assertEqual((begin.action_id, seal.phase), (seal.action_id, "commit"))
            self.assertNotIsInstance(seal, FollowingAction)
            self.assertEqual(await self.result(), "completed")
            end, = self.send(engine.feed(batch(tokens(";key('Return')")))[0])
            self.assertIsInstance(end, FollowingAction)
            self.assertEqual(end.after, begin.action_id)
            self.assertEqual(await self.result(), "completed")
            self.assertEqual(self.device.events, [("text", "a"), ("text", "b"),
                                                  ("down", "Return"), ("up", "Return")])
            final, = engine.feed(batch(tokens(tail), finish="stop"))
            self.assertFalse(self.send(final))
            self.assertTrue(self.desk.sealed(final))

    async def test_failure_stops_siblings_only(self):
        def write(char):
            if char == "b":
                raise Refused
            self.device.events.append(("text", char))

        self.device.text = write
        source = ""
        for call in ("type('ab')", ";key('Return')", ";click(10,15)"):
            self.send(part(call, len(source)))
            source += call
        self.send(fragment("key('y')", "other"))
        self.assertIn(await self.result(), ("failed", "partial"))
        self.assertEqual([await self.result() for _ in range(3)], ["not_sent", "not_sent", "completed"])
        self.assertEqual(self.device.events, [("text", "a"), ("down", "y"), ("up", "y")])

    async def test_skipped_owned_release_cleans_up_without_dispatching_shortcut(self):
        def refuse(_):
            raise Refused

        self.device.text = refuse
        source = ""
        for call in ("down('Ctrl')", ";type('x')", ";key('s')", ";up('Ctrl')"):
            self.send(part(call, len(source)))
            source += call
        self.assertEqual(await self.result(), "completed")
        self.assertNotEqual(await self.result(), "completed")
        self.assertEqual(await self.result(), "not_sent")
        self.assertEqual(await self.result(), "cancelled")
        self.assertFalse(self.target.held)
        self.assertFalse(self.desk.held)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("up", "Control_L")])

    async def test_bad_suffix_never_replays_prefix_or_executes_later_input(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            source = "key('x')"
            turn.emit(0, "a", "js", phase="delta", args=None, text=source, stream="action")
            first = await run.command()
            for text in (";click(-1,5)", ";key('Return')"):
                turn.emit(0, "a", "js", phase="delta", args=None, text=text, offset=len(source), stream="action")
                source += text
            turn.emit(0, "a", "js", args=fragment(source).arguments_json, stream="action", offset=len(source))
            turn.emit(0, "b", "js", args=fragment("key('k')").arguments_json)
            independent = await run.command()
            self.assertNotEqual(first.action_id, independent.action_id)
            self.assertNotIsInstance(independent, FollowingAction)
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertIn("Earlier actions", run.h.tool_results[0]["content"])
            self.assertIn("step 2: point outside active image", run.h.tool_results[0]["content"])
            self.assertIn("step 2", run.actions.feedback(view(11)))
            self.assertEqual(run.h.tool_results[1]["content"], "")
            self.assertTrue(run.h.commands.empty())

    async def test_cut_retains_early_input_feedback_without_manufacturing_a_tool_ticket(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            source = "key('x')"
            turn.emit(0, "a", "js", phase="delta", args=None, text=source, stream="action")
            first = await run.command()
            turn.emit(0, "a", "js", phase="interrupted", args=None, offset=len(source), stream="action")
            await until(lambda: bool(run.actions.notes))
            self.assertIn("remaining js actions not sent", run.actions.feedback(view(11)))
            self.assertIn("interrupted after 1 closed step", run.actions.feedback(view(11)))
            self.assertIn(first.action_id, run.actions.pending)
            self.assertFalse(run.h.tool_results)
            self.assertTrue(run.h.commands.empty())

    async def test_focus_changed_after_closed_type(self):
        self.send(part("type('a')"))
        self.assertEqual(await self.result(), "completed")
        self.device.focus += 1
        self.send(part(";key('Return')", len("type('a')")))
        self.assertNotEqual(await self.result(), "completed")
        self.assertEqual(self.device.events, [("text", "a")])

    async def test_refused_timed_sibling_does_not_cancel_independent_timer(self):
        def down(key):
            if key == "x":
                raise Refused
            self.device.events.append(("down", key))

        self.device.down = down
        self.send(fragment("key('y',160)", "independent"))
        await until(lambda: "y" in self.target.held)
        self.send(part("key('x')"))
        self.send(part(";key('Return')", len("key('x')")))
        states = [await self.result() for _ in range(3)]
        self.assertCountEqual(states, ["completed", "failed", "not_sent"])
        self.assertEqual(self.device.events, [("down", "y"), ("up", "y")])

    async def test_timing_group_overlaps_then_following_action_waits(self):
        code = "group(() => { key('w',140); key('space',40,{at:20}); })"
        self.send(part(code))
        self.send(part(";key('a')", len(code)))
        self.assertEqual([await self.result(), await self.result()], ["completed"] * 2)
        self.assertEqual(self.device.events, [("down", "w"), ("down", "space"), ("up", "space"),
                                              ("up", "w"), ("down", "a"), ("up", "a")])

    async def test_group_is_a_new_clock_even_when_preceded_by_a_long_key(self):
        source = "key('w',100)"
        self.send(part(source))
        action, = self.send(part(";group(() => {key('space',40,{at:0})})", len(source)))
        self.assertFalse(action.same_clock)
        self.assertEqual([await self.result(), await self.result()], ["completed"] * 2)
        self.assertEqual(self.device.events, [("down", "w"), ("up", "w"), ("down", "space"), ("up", "space")])

    async def test_one_cli_result_even_when_both_already_sent(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            source = ""
            for text in ("key('x')", ";key('y')"):
                turn.emit(0, "a", "js", phase="delta", text=text, offset=len(source), args=None, stream="action")
                source += text
                self.assertEqual((await run.command()).name, "timeline")
            turn.emit(0, "a", "js", args=fragment(source).arguments_json, stream="action", offset=len(source))
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertEqual([r["content"] for r in run.h.tool_results], [""])
            self.assertEqual(len(run.actions.pending), 2)
            self.assertFalse(run.actions.programs)
            self.assertTrue(run.h.commands.empty())
