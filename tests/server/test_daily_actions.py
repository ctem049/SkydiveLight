"""Daily command acceptance and rejection through the same device dispatcher."""

import unittest
from dataclasses import replace

from server.actions import ActionOptions
from server.actions.desktop import Desktop
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_actions import TIMED_PROFILE, command, dispatch, payload
from tests.server.test_live import EXTENDED


class DailyActions(unittest.TestCase):
    def send(self, cmd, options=EXTENDED):
        desk = Desktop(SCOPE, options=options, profile=TIMED_PROFILE)
        result = dispatch(desk, command(cmd))
        if not result:
            self.assertFalse(desk.held)
            self.assertFalse(desk.pending)
        return result

    def test_trailing_wait_has_no_timer_or_device_operation(self):
        action, = self.send("key('a');click(1,1);wait()")
        self.assertEqual(len(payload(action)["motions"]), 2)
        literal, = self.send("type('wait();key(123)')")
        self.assertEqual(payload(literal)["text"], "wait();key(123)")
        for cmd in ("wait(1)", "key('a');wait(3)", "wait();key('b')", "wait();wait()",
                    "key('a');delay(-1)", "key('a');delay(30001)", "key('a');key('F9')"):
            with self.subTest(cmd=cmd):
                self.assertFalse(self.send(cmd))

    def test_limits_before_projection(self):
        for cmd in ("key('a',{repeat:40})", "click(1,1);" * 48, "type({interval:100},'中文')",
                    "key('Ctrl+Shift+a')", "type('a');key('Return')", "drag(1,1,2,2);" * 12):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.send(cmd))
        for cmd in ("key a", "key('a');key b", "click(1,1);" * 49, "move(256,0)",
                    "click(1,1,{count:0})", "key('a',{repeat:41})", "key('a',{hold:30001})",
                    "type({interval:101},'a')", "type('" + "甲" * 33334 + "')",
                    "down('a',{hold:2})", "scroll(1,1,0,11)", "doubleClick()", "scroll(0,0,0,0)"):
            with self.subTest(cmd=cmd[:42]):
                self.assertFalse(self.send(cmd))

    def test_negotiated_holds_and_limits(self):
        keys = replace(EXTENDED, mouse_holds=False)
        self.assertFalse(self.send("mouseDown('left')", keys))
        self.assertTrue(self.send("down('w')", keys))
        self.assertFalse(self.send("down('w')", replace(keys, key_holds=False)))
        act, = self.send("down('w');down('a');delay(100);up('a');up('w')")
        self.assertEqual([m["kind"] for m in payload(act)["motions"]],
                         ["down", "down", "delay", "up", "up"])
        self.assertFalse(self.send("down('w');key('F10')"))
        for kwargs in (dict(mouse_holds=True), dict(key_holds=True, timed_keys=True),
                       dict(key_holds=True, input_ownership=True), dict(key_holds=1)):
            with self.assertRaises(ValueError):
                ActionOptions(**kwargs)

    def test_streamed_type_matches_delay_and_byte_limits(self):
        for delay, text in ((101, "x"), (2, "甲" * 33334), (100, "合规")):
            fragment = replace(command(""), phase="delta", stream="type", delay_ms=delay,
                               text=text, arguments_json=None)
            self.assertEqual(bool(dispatch(Desktop(SCOPE), fragment)), delay == 100)
