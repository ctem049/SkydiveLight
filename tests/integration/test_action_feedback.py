"""Model-facing action evidence with recording devices and synthetic observations."""
import asyncio
from dataclasses import replace
import unittest

from client.input import InputExecutor, Refused, Uncertain
from server.actions.desktop import Desktop
from shared.events import ActionProgress, MotionReceipt, Receipt
from shared.wire import decode, encode
from tests.server.fakes import frame_clock, GRANT, SCOPE, observe, view
from tests.server.test_live import EXTENDED, Run
from .test_js_stream import part
from .test_timed_actions import PROFILE, SCREEN, TIMED, Device, commands, fragment


def desktop(**options):
    return Desktop(SCOPE, options=replace(EXTENDED, **options), profile=PROFILE)


class Feedback(unittest.TestCase):
    def test_group_is_one_step_and_separate_calls_have_separate_numbers(self):
        desk = desktop()
        first = "group(() => { key('w',1200); key('space',150,{at:300}); })"
        list(commands(desk, part(first)))
        list(commands(desk, part(";click(10,12)", len(first))))
        list(commands(desk, fragment("key('Return')", "other")))
        text = desk.feedback(view(11))
        self.assertIn("js1 [frame 10] step 1 group[1=key(w,1200), 2=key(space,150,at=300)]", text)
        self.assertIn("js1 [frame 10] step 2 click(10,12)", text)
        self.assertIn("js3 [frame 10] step 1 key(Return)", text)
        self.assertNotIn("timeline pending", text)

    def test_type_and_display_never_echo_content_or_character_progress(self):
        desk = desktop()
        action, _ = commands(desk, fragment("type('secret');say('hidden');key('Return')"))
        msg = desk.feedback(view(11))
        self.assertIn("step 1 type", msg)
        self.assertIn("step 3 key(Return)", msg)
        desk.record(Receipt(SCOPE, action.action_id, 0, "partial", 12, "typed 17 characters", 36, 17, 1))
        terminal = desk.feedback(view(13))
        self.assertIn("incomplete sequence including type", terminal)
        self.assertNotIn("incomplete type", terminal)
        self.assertIn("Do not repeat the prefix", terminal)
        for token in ("secret", "hidden", "17 characters", "17/36"):
            self.assertNotIn(token, msg + terminal)

    def test_progress_uses_capture_clock_and_reordered_events_cannot_move_backwards(self):
        desk = desktop()
        action, = commands(desk, part("click(7,8)"))
        screen = view(11)
        screen = replace(screen, source=replace(screen.source, captured_ns=100_000_000))
        self.assertIn("awaiting dispatch", desk.feedback(screen))
        desk.dispatched(action)
        self.assertIn("dispatching (device receipt pending)", desk.feedback(screen))
        queued = ActionProgress(SCOPE, action.action_id, 0, "queued", 60_000_000)
        desk.progress(queued)
        self.assertIn("queued (40.0 ms before capture", desk.feedback(screen))
        desk.dispatched(action)
        self.assertNotIn("dispatching", desk.feedback(screen))
        desk.progress(replace(queued, stage="running", changed_ns=110_000_000))
        desk.progress(queued)
        self.assertIn("worker started 10.0 ms after capture", desk.feedback(screen))
        desk.record(Receipt(SCOPE, action.action_id, 0, "completed", 120_000_000,
                            total=1, confirmed=1, uncertain=0))
        desk.progress(queued)
        text = desk.feedback(screen)
        self.assertIn("click(7,8) completed (20.0 ms after capture)", text)
        self.assertNotIn("1/1 operations", text)
        self.assertIn("UI may still be updating", text)
        self.assertNotIn("queued", text)

    def test_aggregate_and_invalid_indices_do_not_guess_which_motion_succeeded(self):
        for kind in (Receipt, MotionReceipt):
            desk = desktop(show_progress=False)
            action, = commands(desk, part("group(() => {key('a');key('b')})"))
            self.assertFalse(desk.feedback(view(11)))
            detail = {} if kind is Receipt else {"members": ("done", "done")}
            desk.record(kind(SCOPE, action.action_id, 0, "partial", 1, "input refused", 2, 1, 0, **detail))
            msg = desk.feedback(view(12))
            self.assertIn("1/2 operations confirmed", msg)
            self.assertNotIn("motions done [", msg)
            self.assertEqual("details inconsistent" in msg, kind is MotionReceipt)


class Delivery(unittest.IsolatedAsyncioTestCase):
    async def test_out_of_order_completion_fault_and_unsent_tail(self):
        for failure in (Refused, Uncertain):
            class Fault(Device):
                def down(self, key):
                    if key == "x":
                        raise failure
                    super().down(key)

            desk = desktop()
            local = Fault()
            target = InputExecutor(GRANT, local, clock=frame_clock(), options=TIMED)
            self.addAsyncCleanup(target.aclose)
            target.bind(view(10).source, SCREEN)
            code = ("group(() => {key('w',800);key('space',35,{at:10});"
                    "key('x',{at:100});click(10,20,{at:150})})")
            action, = commands(desk, part(code))
            target.submit(decode(encode(action)))
            receipt = await asyncio.wait_for(anext(target.receipts()), 2)
            result = decode(encode(receipt))
            self.assertIsInstance(result, MotionReceipt)
            self.assertEqual(result.fault, 3)
            self.assertEqual(result.members, ("uncertain", "done",
                                              "not_sent" if failure is Refused else "uncertain", "not_sent"))
            self.assertFalse(target.held)
            self.assertFalse(any(e[0] == "move" for e in local.events))
            desk.record(result)
            msg = desk.feedback(view(11))
            self.assertIn("fault at motion 3", msg)
            self.assertIn("motions done [2]", msg)
            self.assertIn("motions uncertain [1]" if failure is Refused else "motions uncertain [1,3]", msg)
            self.assertIn("motions not sent [3,4]" if failure is Refused else "motions not sent [4]", msg)
            self.assertIn("Do not repeat", msg)

    async def test_next_observation_has_exact_actions_before_js_commit(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            source = "click(10,12)"
            turn.emit(0, "a", "js", phase="delta", text=source, args=None, stream="action")
            first = await run.command()
            turn.emit(0, "a", "js", phase="delta", text=";key('Return')", args=None,
                      stream="action", offset=len(source))
            second = await run.command()
            run.actions.record(Receipt(SCOPE, first.action_id, 0, "completed", 10))
            run.actions.progress(ActionProgress(SCOPE, second.action_id, 0, "queued", 10))
            run.source.send(observe(11))
            text, _, _ = await asyncio.wait_for(turn.added.get(), 2)
            self.assertIn("step 1 click(10,12) completed", text)
            self.assertIn("step 2 key(Return) queued", text)
            self.assertLess(text.index("step 1"), text.index("step 2"))
            self.assertFalse(run.h.tool_results)
            self.assertTrue(run.h.commands.empty())
