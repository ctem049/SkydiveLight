"""Daily A17–22, A27–28 and A30 on a synthetic clock, clipboard and Win32 boundary."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from client.input import InputOptions, Refused, Uncertain
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.packets import EXTENDED, KEY_UP, SCANCODE, VK, edge

from .fakes import Device
from .test_experience import Editor
from .test_paste import Browser, SNAPSHOT
from .test_stream import FULL, packet
from .test_submission import Race, Scenario
from . import test_experience


class Timing(Scenario):
    def setUp(self):
        self.attach(Device())

    def times(self):
        return [ns // 1_000_000 for ns, _ in self.device.events]

    def test_A17_direction_repeat_and_chord_groups(self):
        self.run_action("key", chords=[["Right"]], repeat=3)
        self.assertEqual(self.times(), [0, 35, 47, 82, 94, 129])
        self.assertEqual(self.clock.ns, 129_000_000)
        self.attach(Device())
        self.run_action("key", chords=[["Left"], ["Right"]])
        self.assertEqual(self.times(), [0, 35, 47, 82])

    def test_A18_single_and_double_with_explicit_zero(self):
        self.run_action("click", button=1)
        self.run_action("click", button=1, repeat=2)
        self.run_action("click", button=1, repeat=2, delay_ms=0)
        self.assertEqual(self.times(), [0, 35, 35, 70, 82, 117, 117, 152, 152, 187])

    def test_A19_explicit_final_delay_precedes_next_call(self):
        self.run_action("key", chords=[["Tab"]], repeat=2, delay_ms=20)
        self.run_action("click", button=1, repeat=2, delay_ms=7)
        self.run_action("type", text="AB", delay_ms=5)
        self.run_action("click", button=1)
        self.assertEqual(self.times(), [0, 35, 55, 90, 110, 145, 152, 187, 194, 199, 204, 239])

    def test_A19_stop_in_tail_wait_skips_remaining_actions(self):
        self.clock.timeout = 40_000_000
        result = self.run_action("sequence", steps=[
            dict(name="key", arguments={"chords": [["Tab"]], "delay_ms": 50}),
            dict(name="click", arguments={"button": 1})])
        self.assertEqual(result.status, "partial")
        self.assertEqual([e for _, e in self.device.events], [("down", "Tab"), ("up", "Tab")])
        self.assertFalse(self.runner.pressed)

    def test_A28_opt_in_repress_gap_click_hold_and_other_keys(self):
        self.assertTrue(InputOptions().game_mode)
        with self.assertRaises(ValueError):
            InputOptions(game_mode=1)
        for game, gap, hold in ((False, 0, 35), (True, 25, 35)):
            self.attach(Device(), options=replace(FULL, game_mode=game))
            self.run_action("key", chords=[["Right"]], repeat=2, delay_ms=0)
            self.run_action("key", chords=[["a"]])
            self.run_action("click", button=1)
            self.run_action("type", text="甲b", delay_ms=3)
            self.assertEqual(self.times(), [0, 35, 35+gap, 70+gap, 70+gap, 105+gap,
                                            105+gap, 105+gap+hold, 105+gap+hold, 108+gap+hold])

    def test_A28_explicit_hold_across_turns_and_interrupted_click(self):
        self.attach(Device(), options=replace(FULL, game_mode=True))
        for _ in range(2):
            self.run_action("keydown", chords=[["Shift_R"]])
            self.run_action("keyup", chords=[["Shift_R"]])
        self.assertEqual(self.times(), [0, 35, 60, 95])
        self.clock.timeout = 99_000_000
        self.assertEqual(self.run_action("click", button=1).status, "partial")
        self.assertEqual([e for _, e in self.device.events[-2:]], [("down", 1), ("up", 1)])
        self.assertFalse(self.runner.pressed)


class Mapping(TestCase):
    def check(self, key, mapped, mode, expected):
        down, up = edge(key, mapped, mode)
        vk, scan, flags = expected
        self.assertEqual((down.key.vk, down.key.scan, down.key.flags), expected)
        self.assertEqual((up.key.vk, up.key.scan, up.key.flags), (vk, scan, flags | KEY_UP))

    def test_A20_fixed_navigation_and_invalid_layout_fallback(self):
        for key, code in (("Right", 0x4D), ("Left", 0x4B), ("Up", 0x48), ("Down", 0x50), ("space", 57)):
            flags = 0 if key == "space" else EXTENDED
            for invalid in (0, 0xE100, 0xE11D, 0xE0FF, -1, 0x80, 0x12A8):
                self.check(key, invalid, "paired", (VK[key], code, flags))
                self.check(key, invalid, "navigation", (0, code, flags | SCANCODE))
                self.check(key, invalid, "vk", (VK[key], 0, flags))
                self.check(key, invalid, "scan", (VK[key], 0, flags))
                self.check("a", invalid, "paired", (65, 0, 0))

    def test_A20_enter_identity_right_shift_and_foreground_e0(self):
        for key, code, flags in (("Return", 0x1C, 0), ("KP_Enter", 0x1C, EXTENDED),
                                 ("Shift_R", 0x36, 0), ("Control_R", 0x1D, EXTENDED)):
            for mapped in (code, code | 0xE000):
                self.check(key, mapped, "paired", (VK[key], code, flags))
                self.check(key, mapped, "scan", (0, code, flags | SCANCODE))
                for mode in ("navigation", "vk"):
                    self.check(key, mapped, mode, (VK[key], 0, flags))


class NativeBatch(Scenario):
    def setUp(self):
        self.api = Race()
        self.attach(WindowsDevice(api=self.api))

    def test_A21_ctrl_c_down_in_one_write_even_if_focus_changes_after_it(self):
        self.api.after = lambda: setattr(self.api, "current", (19, 11, 20, 17, None))
        result = self.run_action("key", chords=[["Control_L", "c"]])
        self.assertEqual(result.status, "completed")
        self.assertEqual([[k.key.vk for k in batch] for batch in self.api.sent],
                         [[162, 67], [67], [162]])
        self.assertEqual(self.clock.ns, 35_000_000)
        self.assertFalse(self.device._releases or self.runner.pressed)

    def test_A21_final_permit_fails_closed_for_chord_and_click(self):
        for name, args in (("key", dict(chords=[["Control_L", "c"]])), ("click", dict(button=1))):
            self.setUp()
            self.api.before = lambda: setattr(self.api, "current", (19, 11, 20, 17, None))
            self.assertEqual(self.run_action(name, **args).status, "cancelled")
            self.assertFalse(self.api.sent or self.runner.pressed or self.device._releases)

    def test_A21_partial_press_cleans_only_accepted_down_and_never_retries(self):
        for name, args in (("key", dict(chords=[["Control_L", "c"]])), ("click", dict(button=1))):
            self.setUp()
            # The mouse down stands alone. A definite up refusal permits one cleanup up.
            self.api.counts = [1, 1] if name == "key" else [1, 0, 1]
            self.assertEqual(self.run_action(name, **args).status, "unknown" if name == "key" else "partial")
            self.assertEqual([len(batch) for batch in self.api.sent], [2, 1] if name == "key" else [1, 1, 1])
            up = self.api.sent[-1][0]
            if name == "key":
                self.assertEqual((up.key.vk, up.key.flags), (162, KEY_UP))
            else:
                self.assertEqual(up.mouse.flags, 4)
            self.assertFalse(self.runner.pressed or self.device._releases or self.runner.broken)

    def test_A21_failed_cleanup_or_unprovable_count_stops_grant(self):
        for counts in ([1, 0, 0], [3], [None], [True]):
            self.setUp()
            self.api.counts = counts.copy()
            self.assertEqual(self.run_action("click", button=1).status, "unknown")
            self.runner.release()
            self.assertEqual(len(self.api.sent), len(counts))
            self.assertTrue(self.runner.broken)

    def test_A21_physical_hold_and_revoke_during_chord_dwell(self):
        self.api.physical = {VK["c"]}
        self.assertEqual(self.run_action("key", chords=[["Control_L", "c"]]).status, "failed")
        self.assertFalse(self.api.sent)
        self.api.physical.clear()
        self.clock.timeout = 10_000_000
        self.assertEqual(self.run_action("key", chords=[["Control_L", "c"]]).status, "partial")
        self.assertEqual([[p.key.vk for p in batch] for batch in self.api.sent],
                         [[162, 67], [67], [162]])
        self.assertFalse(self.runner.pressed or self.device._releases)

    def test_A21_game_click_is_separate_and_last_permit_still_checked(self):
        self.attach(WindowsDevice(api=self.api), options=replace(FULL, game_mode=True))
        self.run_action("click", button=1)
        self.assertEqual([[p.mouse.flags for p in group] for group in self.api.sent], [[2], [4]])
        self.assertEqual(self.clock.ns, 35_000_000)


class Clear(Scenario):
    def test_A22_restore_after_definite_failure_only_at_same_focus(self):
        class Reject(Device):
            def text(self, char):
                raise Refused
        self.attach(Reject())
        self.run_action("keydown", chords=[["Control_L"]])
        result = self.run_action("type", clearmodifiers=True, text="x")
        self.assertEqual(result.status, "partial")
        self.assertEqual(set(self.runner.pressed), {"Control_L"})
        self.assertEqual([e for _, e in self.device.events],
                         [("down", "Control_L"), ("up", "Control_L"), ("down", "Control_L")])

    def test_A22_changed_focus_or_unknown_does_not_restore_or_leak(self):
        for event in ("focus", "unknown", "stop"):
            class Changed(Device):
                def text(inner, char):
                    if event == "focus":
                        inner.focus = 2
                    elif event == "stop":
                        self.clock.stop()
                    else:
                        raise Uncertain
            self.attach(Changed())
            self.run_action("keydown", chords=[["Shift_R"]])
            result = self.run_action("type", clearmodifiers=True, text="x")
            self.assertNotEqual(result.status, "completed")
            self.assertTrue(result.all_holds_released)
            self.assertFalse(self.runner.pressed)
            self.assertEqual([e for _, e in self.device.events],
                             [("down", "Shift_R"), ("up", "Shift_R")])


class Paste(test_experience.Exercise):
    async def test_A27_allowed_stream_backlog_with_delay_and_rich_edit_multiline(self):
        for name in ("Edit", "RichEdit20A", "RichEditD2DPT", "RICHEDIT50W"):
            editor = Editor()
            editor.name = name
            self.make(editor)
            text = "中文 ab\r\n表情😀\n" * 4
            self.ex.submit(packet(1, "begin", text=text, delay_ms=30, allow_paste=True))
            await self.execute(packet(1, "commit", len(text)))
            self.assertEqual(editor.chunks, [text])
            self.assertEqual(editor.board.result(), SNAPSHOT)
            self.assertFalse(editor.sent)
            await self.ex.aclose()

    async def test_A27_browser_vs_unsupported_console(self):
        for name in ("Chrome_WidgetWin_1", "MozillaWindowClass", "Scintilla", "ConsoleWindowClass"):
            browser = Browser(name)
            self.make(browser)
            text = "中文😀\n" * 8
            with patch("client.platform.windows.input.paste.sleep"):
                self.ex.submit(packet(1, "begin", text=text, delay_ms=3, allow_paste=True))
                await self.execute(packet(1, "commit", len(text)))
            if name == "ConsoleWindowClass":
                self.assertEqual(len(browser.sent), len(text))
                self.assertFalse(browser.board.reads)
            else:
                self.assertEqual([[p.key.vk for p in row] for row in browser.sent], [[162, 86, 86, 162]])
            self.assertEqual(browser.board.result(), SNAPSHOT)
            await self.ex.aclose()


class Screens(Scenario):
    def test_A30_offset_screens_route_via_shared_edge(self):
        layout = ((-256, 0, 0, 256), (0, 160, 256, 768))
        self.attach(Device(), screens=layout)
        self.run_action("mousemove", x=280, y=200)
        self.assertEqual([e for _, e in self.device.events], [("move", 24, 200)])
        self.device.pointer = (-10, 0)
        self.run_action("mousedown", button=1)
        result = self.run_action("mousemove", x=480, y=400)
        self.assertEqual(result.status, "completed")
        path = [(-10, 0)] + [e[1:] for _, e in self.device.events[1:] if e[0] == "move"]
        self.assertEqual(path[-1], (224, 400))
        self.assertTrue(all(self.binding.contains(p) and self.binding._covered(q, p)
                            for q, p in zip(path, path[1:])))
        self.assertEqual(self.run_action("mouseup", button=1).status, "completed")
        self.assertFalse(self.runner.pressed)

    def test_A30_disconnected_drag_refused_but_point_move_allowed(self):
        layout = ((-256, 0, 0, 256), (2, 160, 256, 768))
        self.attach(Device(), screens=layout)
        self.run_action("mousedown", button=1)
        self.assertEqual(self.run_action("mousemove", x=480, y=400).status, "failed")
        self.assertFalse(self.runner.pressed)
        self.assertEqual(self.run_action("mousemove", x=480, y=400).status, "completed")
        self.assertEqual(self.device.pointer, (224, 400))
        with self.assertRaises(ValueError):
            self.binding.point(256, 0)
