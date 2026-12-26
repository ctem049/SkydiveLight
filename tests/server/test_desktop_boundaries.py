"""Desktop-only authorization and plain-text display checks on synthetic events."""

from dataclasses import replace
from itertools import count
import json
import unittest

from server.actions.desktop import Desktop
from shared.actions import Operation
from tests.standalone_tools import Structured
from server.actions.short_js import ShortJS
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_live import EXTENDED
from tests.server.test_actions import TIMED_PROFILE, dispatch, command, payload
from tests.server.test_live import Run, until


class DesktopBoundaries(unittest.TestCase):
    def setUp(self):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        self.ids = count()

    def plan(self, fragment):
        return self.desk.plan(fragment, view(10), GRANT, 0)

    def send(self, cmd):
        return dispatch(self.desk, replace(command(cmd), call_id=str(next(self.ids))))

    def display(self, name, args):
        argument = args["text"] if name == "say" else args
        return self.send(f"{name}({json.dumps(argument, ensure_ascii=False)})")

    def test_reserved_and_unlisted_keys_are_atomic_rejections(self):
        self.assertTrue(self.send("down('Ctrl_R')"))
        for key in ("F8", "f9", "F10", "VK_F8", "vk_f9", "vK_F10", "F13", "F24",
                    "Super_L", "Win", "Meta", "Print", "Caps_Lock", "Pause", "Menu",
                    "KP_7", "Numpad7", "KP7", "Num_7", "VK_NUMPAD7", "KP_Decimal",
                    "semicolon", "plus", "minus", "NumLock"):
            for fmt in ("key('{}')", "down('{}')", "up('{}')", "key('Alt+{}')",
                        "up('RCtrl');mouseDown('left');key('{}')",
                        "key('a');key('{}');key('b')"):
                cmd = fmt.format(key)
                with self.subTest(cmd=cmd):
                    before = dict(self.desk.held)
                    self.assertFalse(self.send(cmd))
                    self.assertEqual(self.desk.held, before)
                    self.assertEqual(len(self.desk.pending), 1)
        self.assertTrue(self.send("up('RightCtrl');key('F11')"))
        self.assertEqual(payload(self.send("type('F8 F9 F10')")[0])["text"], "F8 F9 F10")

    def test_authorized_keys_and_explicit_aliases(self):
        names = ("Tab Enter return BackSpace back_space vk_back ctrl alt shift escape esc space "
                 "left right up down home end delete insert page_up page_down prior next pgdown "
                 "CtrlRight AltRight ShiftRight RCtrl RAlt RShift VK_RCONTROL VK_RMENU VK_RSHIFT "
                 "kp_enter numpadenter numpad_enter numpadadd numpadsubtract numpadmultiply "
                 "numpaddivide ArrowLeft RightArrow VK_UP DownArrow").split()
        names.extend("abcdefghijklmnopqrstuvwxyz0123456789")
        names.extend(f"F{i}" for i in (1, 2, 3, 4, 5, 6, 7, 11, 12))
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(self.send(f"key('{name}')"))

    def test_injected_decoder_cannot_expand_desktop_keys(self):
        class Other(Structured):
            def decode(self, fragment, prefix, view):
                return [Operation("keydown", {"chords": [["Alt_R"]]}),
                        Operation("key", {"chords": [["F9"]]})]

        self.desk = Desktop(SCOPE, protocol=Other())
        self.assertFalse(self.plan(replace(command(""), name="click", arguments_json="{}")))
        self.assertFalse(self.desk.pending or self.desk.held)

    def test_schema_limits_and_complete_plain_text(self):
        self.assertEqual([t["function"]["name"] for t in self.desk.declarations(GRANT)], ["js"])
        for name, base, limit in (
                ("say", {}, 2048),
                ("annotate", {"shape": "label", "points": [[2, 3]]}, 96),
                ("annotate", {"shape": "line", "points": [[2, 3], [4, 5]]}, 96)):
            valid = "😀" * (limit - 2) + "\n\t"
            result, = self.display(name, dict(base, text=valid))
            self.assertEqual(payload(result)["text"], valid)
            for bad in ("", " \n\t ", valid + "!", "a\x00", "a\r", "a\x1b",
                        "a\u200b", "a\ufffd", "a\ud800", 1, None):
                with self.subTest(name=name, bad=repr(bad)[:8]):
                    self.assertFalse(self.display(name, dict(base, text=bad)))
        self.assertTrue(self.display("annotate", {"shape": "line", "points": [[0, 1], [1, 0]]}))
        self.assertFalse(self.display("annotate", {"shape": "label", "points": [[0, 1]]}))

    def test_streamed_captions_defer_blank_and_count_unicode_once(self):
        for protocol in (ShortJS(), Structured()):
            self.desk = Desktop(SCOPE, protocol=protocol)
            f = replace(command(""), name="say", phase="delta", stream="say",
                        text=" \t", arguments_json=None)
            self.assertFalse(self.plan(f))
            self.assertFalse(self.plan(f))
            chunk = replace(f, offset=2, text="😀" * 2045)
            self.assertEqual(payload(self.plan(chunk)[0])["text"], f.text + chunk.text)
            self.assertFalse(self.plan(chunk))
            overlap = replace(f, offset=2046, text="😀好")
            self.assertEqual(payload(self.plan(overlap)[0])["text"], "好")
            full = f.text + chunk.text + "好"
            if isinstance(protocol, ShortJS):
                final, = dispatch(self.desk, replace(command(f"say({json.dumps(full, ensure_ascii=False)})"),
                                                      offset=2048, stream="say"))
            else:
                final, = self.plan(replace(f, phase="commit", offset=2048, text="",
                                           arguments_json=json.dumps({"text": full})))
            self.assertEqual(payload(final)["phase"], "commit")
            self.assertEqual(payload(final)["text"], "")
            self.assertEqual(payload(final)["snapshot"], full)
            self.assertFalse(self.desk.notes)

    def test_bad_prefix_or_commit_cannot_emit_extra_text(self):
        for invalid in ("\x1b", "\r", "\ufffd", "\u200b", "b" * 2048):
            for phase in ("delta", "commit"):
                self.desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
                f = replace(command(""), name="say", phase="delta", stream="say",
                            text="a", arguments_json=None)
                self.assertEqual(payload(self.plan(f)[0])["text"], "a")
                args = json.dumps({"text": "a" + invalid}) if phase == "commit" else None
                cancel, = self.plan(replace(f, phase=phase, offset=1, text=invalid,
                                            arguments_json=args))
                self.assertEqual(payload(cancel)["phase"], "cancel")
                self.assertEqual(payload(cancel)["text"], "")
                self.assertEqual(payload(cancel)["snapshot"], "")
                self.assertIn("say interrupted", self.desk.feedback(view(10)))
                self.assertFalse(self.plan(replace(f, phase="commit", offset=1, text="b",
                                                   arguments_json='{"text":"ab"}')))

    def test_whitespace_only_final_or_interruption_never_displays(self):
        for phase in ("commit", "interrupted"):
            self.desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
            f = replace(command(""), name="say", phase="delta", stream="say",
                        text="\t ", arguments_json=None)
            self.assertFalse(self.plan(f))
            self.assertFalse(self.plan(replace(f, phase=phase, text="", offset=2,
                                               arguments_json=json.dumps({"text": f.text}))))
            self.assertIn("say interrupted", self.desk.feedback(view(10)))


class DesktopAcrossTurns(unittest.IsolatedAsyncioTestCase):
    async def test_user_hotkeys_never_dispatch_in_subsequent_turn(self):
        run = Run(self, protocol=None, profile=TIMED_PROFILE)
        first = await run.start()
        first.emit(0, "hold", "js", args=command("down('RightShift')").arguments_json)
        await run.command()
        first.end()
        await until(lambda: bool(run.h.results))
        second = await run.start(11)
        for i, cmd in enumerate(("key('F8')", "key('Ctrl+F9')", "up('RShift');key('VK_F10')",
                                 "up('RightShift');key('F12')")):
            second.emit(0, str(i), "js", args=command(cmd).arguments_json)
        result = await run.command()
        self.assertEqual(payload(result)["motions"][-1]["keys"], ["F12"])
        self.assertTrue(run.h.commands.empty())
