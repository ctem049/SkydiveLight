"""Synthetic safety checks through the public dispatcher and continuous Harness."""

from dataclasses import replace
from itertools import count
import unittest

from server.actions.desktop import Desktop
from shared.events import Control, Receipt
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_live import EXTENDED
from tests.server.test_actions import TIMED_PROFILE, dispatch, command, payload
from tests.server.test_live import Run, until


class HoldTests(unittest.TestCase):
    def setUp(self):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        self.serial = count()

    def send(self, text):
        f = replace(command(text), call_id=str(next(self.serial)))
        return dispatch(self.desk, f)

    def reject(self, text):
        before = dict(self.desk.held)
        pending = set(self.desk.pending)
        self.assertEqual(self.send(text), (), text)
        self.assertEqual(self.desk.held, before, text)
        self.assertEqual(set(self.desk.pending), pending, text)

    def test_not_sent_rolls_back_only_the_affected_change(self):
        def finish(action, status):
            self.desk.record(Receipt(SCOPE, action.action_id, 0, status, 10))

        for press, release in (("down('Left')", "up('Left')"), ("mouseDown('left')", "mouseUp('left')")):
            finish(self.send(press)[0], "not_sent")
            self.assertFalse(self.desk.held)
            down, = self.send(press)
            up, = self.send(release)
            finish(up, "not_sent")
            finish(down, "completed")
            self.reject(press)
            finish(self.send(release)[0], "completed")
            down, = self.send(press)
            up, = self.send(release)
            finish(down, "not_sent")
            finish(up, "not_sent")
            self.assertFalse(self.desk.held)
            down, = self.send(press)
            up, = self.send(release)
            finish(up, "completed")
            finish(down, "unknown")
            self.assertFalse(self.desk.held)

    def test_unmatched_release_duplicate_down_tap_drag_and_recovery(self):
        # A timeline release may stop an outstanding timer. Only the device knows
        # whether it is still running. A redundant release must not create a hold.
        for release in ("up('a')", "mouseUp('left')"):
            self.assertTrue(self.send(release))
            self.assertFalse(self.desk.held)
        for bad in ("down('a a')", "mouseDown('4')", "mouseUp('left',2)"):
            self.reject(bad)
        self.assertTrue(self.send("down('W');mouseDown('left')"))
        for bad in ("down('w')", "key('W')", "key('ctrl+w')", "mouseDown('left')", "click(0,0,{button:'left'})",
                    "doubleClick(0,0,{button:'left'})", "drag(2,3,4,5,{button:'left'})"):
            self.reject(bad)
        self.assertTrue(self.send("key('a');move(8,9);click(0,0,{button:'middle'});scroll(2,2,0,1)"))
        self.assertTrue(self.send("up('w');mouseUp('left');key('W');click(0,0,{button:'left'})"))
        self.assertFalse(any(state for state, _ in self.desk.held.values()))

    def test_illegal_tail_does_not_install_or_release_any_hold(self):
        self.reject("down('rightCtrl');mouseDown('left');down('Ctrl_R')")
        self.assertFalse(self.desk.held)
        self.assertTrue(self.send("down('Alt_R');mouseDown('middle')"))
        self.reject("up('rightAlt');mouseUp('middle');down('a');click(0,0,{button:'left'});down('a')")
        self.assertTrue(self.send("up('RAlt');mouseUp('middle')"))
        self.reject("down('Spacebar');key('space')")
        self.reject("mouseDown('right');drag(2,3,4,5,{button:'right'})")

    def test_aliases_map_to_distinct_sides_and_same_physical_keys(self):
        for canonical, aliases in (
                ("Left", ["ArrowLeft", "LeftArrow", "VK_LEFT"]),
                ("Right", ["ArrowRight", "RightArrow", "VK_RIGHT"]),
                ("Up", ["ArrowUp", "UpArrow", "VK_UP"]),
                ("Down", ["ArrowDown", "DownArrow", "VK_DOWN"]),
                ("space", ["Spacebar", "space", "VK_SPACE"]),
                ("Control_R", ["RightCtrl", "RCtrl", "VK_RCONTROL", "ControlRight"]),
                ("Alt_R", ["RightAlt", "AltRight", "RAlt", "VK_RMENU"]),
                ("Shift_R", ["RightShift", "ShiftRight", "RShift", "VK_RSHIFT"]),
                ("KP_Subtract", ["NumpadSubtract", "KP_Subtract", "VK_SUBTRACT"]),
                ("KP_Add", ["NumPadPlus", "KP_Add", "VK_ADD"]),
                ("KP_Enter", ["NumPadEnter", "KP_Enter", "NumEnter"])):
            for alias in aliases:
                with self.subTest(alias=alias):
                    action, = self.send(f"down('{alias}')")
                    self.assertEqual(payload(action)["motions"][0]["keys"], [canonical])
                    self.reject(f"key('{canonical}')")
                    self.assertTrue(self.send(f"up('{canonical}')"))
        for name in ("Ctrl", "Alt", "Shift"):
            self.assertTrue(self.send(f"down('Left{name}');down('Right{name}')"))
            self.assertTrue(self.send(f"up('{name}')"))
            self.assertIn(("key", name.replace("Ctrl", "Control") + "_R"), self.desk.held)
            self.assertTrue(self.send(f"up('Right{name}')"))

    def test_shortcuts_in_chords_chains_and_across_calls(self):
        for bad in ("key('Ctrl+Alt+T')", "key('Alt+F2')", "key('F2+Alt_R')", "key('VK_MENU+VK_F2')",
                    "key('ctrl_R+VK_RMENU+VK_T')", "down('ctrl');down('alt');down('t')",
                    "down('alt');key('F2')", "down('RShift');key('RightAlt+f2')"):
            self.reject(bad)
        self.assertTrue(self.send("down('RightAlt')"))
        self.reject("key('F2')")
        self.reject("down('Ctrl');key('t')")
        self.assertTrue(self.send("key('Ctrl+c');key('F3');move(10,10);up('Alt_R');key('F2')"))
        self.assertTrue(self.send("key('ctrl+t')"))

    def test_unknown_state_is_local_and_never_assumed_released(self):
        action, = self.send("down('Alt');mouseDown('right')")
        self.desk.record(Receipt(SCOPE, action.action_id, 0, "partial", 15))
        for bad in ("down('Alt')", "key('Alt')", "key('F2')", "key('ctrl+t')",
                    "mouseDown('right')", "click(0,0,{button:'right'})"):
            self.reject(bad)
        self.reject("click(0,0,{button:'left'});key('F3');key('ctrl+c');move(0,0)")
        self.reject("key('s')")
        self.desk.invalidate(Control(SCOPE, 1, "pause"))
        self.assertFalse(self.desk.held)
        self.desk.invalidate(Control(SCOPE, 2, "resume"))
        self.assertTrue(self.send("click(0,0,{button:'right'});key('F2')"))

    def test_release_receipt_failure_and_out_of_order_result(self):
        down, = self.send("down('a')")
        release, = self.send("up('a')")
        self.desk.record(Receipt(SCOPE, release.action_id, 0, "unknown", None))
        self.desk.record(Receipt(SCOPE, down.action_id, 0, "completed", 10))
        self.reject("key('a')")
        self.reject("key('b')")
        self.assertTrue(self.send("up('a')"))
        self.assertTrue(self.send("key('b')"))


class HoldAcrossTurns(unittest.IsolatedAsyncioTestCase):
    async def test_active_modifiers_protect_next_turn_without_stopping_it(self):
        run = Run(self, protocol=None, profile=TIMED_PROFILE)
        first = await run.start()
        first.emit(0, "hold", "js", args=command("down('RCtrl');down('RAlt')").arguments_json)
        await run.command()
        first.end()
        await until(lambda: bool(run.h.results))
        second = await run.start(11)
        for i, cmd in enumerate(("key('t')", "key('F2')", "key('c')")):
            second.emit(0, str(i), "js", args=command(cmd).arguments_json)
        self.assertEqual(payload(await run.command())["motions"][0]["keys"], ["c"])
        self.assertTrue(run.h.commands.empty())
        second.emit(0, "release", "js", args=command("up('RAlt');key('t')").arguments_json)
        self.assertEqual((await run.command()).name, "timeline")
