"""Clocked runner and synthetic Win32 calls. Never open the actual user desktop."""

import asyncio
from dataclasses import replace
import json
import threading
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from client.input import InputExecutor, Refused, Uncertain
from client.input.contract import Binding, Interrupted, decode
from client.input.runner import Job, Runner
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.native import Native
from client.platform.windows.input.packets import KEY_UP
from shared.events import Action, Basis, Control
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame
from .fakes import Device
from .test_executor import FULL
from .test_paste import Browser, SNAPSHOT


SCREEN = ((0, 0, 512, 768),)


class Clock:
    def __init__(self):
        self.ns = 0
        self.valid = True
        self.timeout = None

    def wait(self, job, ms):
        self.ns += round(ms * 1e6)
        if not self.valid or self.timeout is not None and self.ns >= self.timeout:
            self.valid = False
            raise Interrupted

    def stop(self):
        self.valid = False


class Effects(list):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def append(self, event):
        super().append((self.clock.ns, event))


class Scenario(TestCase):
    def attach(self, device, *, options=FULL, screens=SCREEN):
        self.binding = Binding.make(frame(10), screens)
        self.clock = Clock()
        self.device = device
        self.device.events = Effects(self.clock)
        self.runner = Runner(device, options, self.clock.wait, lambda *_: None,
                             clock=lambda: self.clock.ns)
        self.counter = 0

    def run_action(self, verb, *, action_id=None, **args):
        self.counter += 1
        action = Action(action_id or f"op/{self.counter}", 0, Basis("R", 0, self.binding.frame),
                        verb, json.dumps(args))
        steps = decode(action, self.binding, self.runner.options)
        return self.runner.run(Job(action, self.binding, steps, 0))


class Timing(Scenario):
    def setUp(self):
        self.attach(Device())

    def test_minimum_is_shared_across_ordinary_taps_holds_and_modifiers(self):
        for key in ("a", "Alt_L", "Control_R", "Shift_L", "Shift_R"):
            for tap in (35, 51):
                self.attach(Device(), options=replace(FULL, tap_ms=tap))
                self.run_action("keydown", chords=[[key]])
                self.clock.ns += 11_000_000
                self.run_action("keyup", chords=[[key]])
                self.assertEqual(self.clock.ns, tap * 1_000_000)
                self.run_action("key", chords=[[key]])
                self.assertEqual(self.clock.ns, tap * 2_000_000)
                self.run_action("keydown", chords=[[key]])
                self.clock.ns += 60_000_000
                self.run_action("keyup", chords=[[key]])
                self.assertEqual(self.clock.ns, (tap * 2 + 60) * 1_000_000)

    def test_explicit_release_interrupted_and_cleanup_ignores_dwell(self):
        self.run_action("keydown", chords=[["Shift_L"]])
        self.clock.ns = 1_000_000
        self.clock.stop()
        self.runner.release()
        self.assertEqual(self.device.events[-1], (1_000_000, ("up", "Shift_L")))
        self.assertFalse(self.runner.pressed)

    def test_cross_turn_drag_interpolates_and_ends_on_original_target(self):
        self.run_action("mousedown", button=1)
        self.clock.ns += 5_000_000  # time spent thinking
        result = self.run_action("mousemove", x=500, y=600)
        self.assertEqual((result.status, result.confirmed, result.total), ("completed", 1, 1))
        self.run_action("mouseup", button=1)
        moves = self.device.events[1:-1]
        self.assertEqual(len(moves), 10)
        self.assertEqual(moves[0][0], 20_000_000)
        self.assertEqual(moves[-1][1], ("move", 500, 600))
        self.assertEqual([b[0] - a[0] for a, b in zip(moves, moves[1:])], [8_333_333] * 9)
        self.assertEqual(self.device.events[-1][0] - moves[-1][0], 16_000_000)
        self.assertFalse(self.runner.pressed)

    def test_tiny_motion_click_and_already_elapsed_holds(self):
        self.run_action("click", x=0, y=0)
        self.assertEqual(self.clock.ns, 35_000_000)
        self.run_action("mousedown", button=2)
        self.clock.ns += 50_000_000
        self.run_action("mousemove", x=2, y=0)
        self.assertEqual(self.clock.ns, 85_000_000)
        self.clock.ns += 60_000_000
        self.run_action("mouseup", button=2)
        self.assertEqual(self.clock.ns, 145_000_000)
        self.assertEqual([e for _, e in self.device.events if e[0] == "move"],
                         [("move", 0, 0), ("move", 2, 0)])

    def test_gap_rejected_even_if_interpolation_does_not_land_inside(self):
        self.attach(Device(), screens=((0, 0, 116, 768), (117, 0, 512, 768)))
        self.run_action("mousedown", button=1)
        result = self.run_action("mousemove", x=480, y=0)
        self.assertEqual(result.status, "failed")
        self.assertEqual([e for _, e in self.device.events], [("down", 1), ("up", 1)])
        self.assertFalse(self.runner.pressed)

    def test_mid_drag_stop_sends_no_more_moves_or_delayed_cleanup(self):
        self.run_action("mousedown", button=1)
        self.clock.timeout = 29_000_000
        result = self.run_action("mousemove", x=480, y=0)
        self.assertEqual((result.status, result.uncertain), ("partial", 1))
        self.assertEqual([e for _, e in self.device.events],
                         [("down", 1), ("move", 48, 0), ("move", 96, 0), ("up", 1)])
        self.assertEqual(self.clock.ns, 36_666_666)
        self.assertFalse(self.runner.pressed)

    def test_trajectory_does_not_continue_after_target_loss(self):
        class Lost(Device):
            def move(self, x, y):
                super().move(x, y)
                self.valid = False

        self.attach(Lost())
        self.run_action("mousedown", button=1)
        result = self.run_action("mousemove", x=480, y=0)
        self.assertEqual(result.status, "partial")
        self.assertEqual([e for _, e in self.device.events],
                         [("down", 1), ("move", 48, 0), ("up", 1)])
        self.assertFalse(self.runner.pressed)

    def test_stream_identity_uses_action_id_even_with_same_basis(self):
        self.run_action("type", action_id="op/1", text="a")
        self.device.focus = 8
        self.assertEqual(self.run_action("type", action_id="op/1", text="b").status, "cancelled")
        self.device.focus = 1
        self.assertEqual(self.run_action("type", action_id="op/1", text="c").status, "cancelled")
        self.assertEqual(self.run_action("type", action_id="op/2", text="d").status, "completed")
        self.assertEqual([e for _, e in self.device.events], [("text", "a"), ("text", "d")])

    def test_unknown_paste_blocks_same_action_but_not_a_new_action(self):
        class Ambiguous(Device):
            def paste(self, text, guard):
                guard()
                raise Uncertain

        self.attach(Ambiguous(), options=replace(FULL, type_paste=True, paste_threshold=1))
        bad = self.run_action("type", action_id="op/1", text="a", allow_paste=True)
        self.assertEqual(bad.status, "unknown")
        self.assertEqual(self.run_action("type", action_id="op/1", text="b").status, "cancelled")
        self.assertEqual(self.run_action("type", action_id="op/2", text="c").status, "completed")
        self.assertEqual(self.device.events, [(0, ("text", "c"))])


class Race(Browser):
    """Run the production ctypes packing and last permit, with Python syscall stubs."""

    def __init__(self, target="Chrome_WidgetWin_1"):
        super().__init__(target)
        self.pointer = (0, 0)
        self.native = Native.__new__(Native)
        self.native.inject = self.inject
        self.native._message = self.message
        self.before = self.after = None

    def send(self, *packets, permit):
        def at_edge():
            if self.before:
                self.before()
            permit()
        return self.native.send(*packets, permit=at_edge)

    def paste_message(self, focus, *, permit):
        def at_edge():
            if self.before:
                self.before()
            permit()
        self.native.paste_message(focus, permit=at_edge)

    def inject(self, count, packets, size):
        self.sent.append(tuple(packets))
        if self.after:
            self.after()
        return self.counts.pop(0) if self.counts else count

    def message(self, focus, *args):
        self.pastes.append(focus)
        if self.after:
            self.after()
        return 1


class FinalPermit(Scenario):
    def setup_device(self, target="Chrome_WidgetWin_1"):
        self.api = Race(target)
        self.attach(WindowsDevice(api=self.api),
                    options=replace(FULL, type_paste=True, paste_threshold=1))

    def test_unbound_device_cannot_inject(self):
        api = Race()
        with self.assertRaises(Refused):
            WindowsDevice(api=api).down("a")
        self.assertFalse(api.sent)

    def test_revoke_at_final_edge_prevents_all_new_native_effects(self):
        for kind, args in (("key", {"chords": [["a"]]}), ("mousedown", {"button": 1}),
                           ("mousemove", {"x": 10, "y": 10}), ("scroll", {"direction": "up"}),
                           ("type", {"text": "😀"})):
            with self.subTest(kind=kind):
                self.setup_device()
                self.api.before = self.clock.stop
                result = self.run_action(kind, **args)
                self.assertEqual((result.status, result.uncertain), ("cancelled", 0))
                self.assertFalse(self.api.sent)
                self.assertFalse(self.runner.broken)
                self.assertFalse(self.runner.pressed)

    def test_revoke_at_final_paste_edge_and_mid_preparation(self):
        for target in ("Edit", "Chrome_WidgetWin_1"):
            self.setup_device(target)
            self.api.before = self.clock.stop
            result = self.run_action("type", text="a", allow_paste=True)
            self.assertEqual(result.status, "cancelled")
            self.assertFalse(self.api.sent)
            self.assertFalse(self.api.pastes)
            self.assertFalse(self.runner.broken)
            self.assertEqual(self.api.board.result(), SNAPSHOT)

    def test_scan_time_revoke_and_post_check_focus_change(self):
        self.setup_device()
        self.api.before_send = self.clock.stop
        result = self.run_action("keydown", chords=[["a"]])
        self.assertEqual(result.status, "cancelled")
        self.assertFalse(self.api.sent)
        self.setup_device()
        self.api.before = lambda: setattr(self.api, "current", (10, 11, 12, 17, None))
        self.assertEqual(self.run_action("type", text="x").status, "cancelled")
        self.assertFalse(self.api.sent)

    def test_return_after_revoke_is_unknown_with_owned_down_released(self):
        self.setup_device()
        self.api.after = self.clock.stop
        result = self.run_action("keydown", chords=[["a"]])
        self.assertEqual((result.status, result.confirmed, result.uncertain), ("unknown", 0, 1))
        self.assertEqual([p[0].key.flags for p in self.api.sent], [0, KEY_UP])
        self.assertFalse(self.runner.pressed)
        self.assertFalse(self.runner.broken)

    def test_unicode_partial_and_revoke_release_only_the_owned_unit(self):
        self.setup_device()
        self.api.counts = [3]
        self.api.after = self.clock.stop
        result = self.run_action("type", text="😀")
        self.assertEqual(result.status, "unknown")
        self.assertEqual(len(self.api.sent), 2)
        self.assertEqual(self.api.sent[-1][0].key.scan, 0xDE00)
        self.assertTrue(self.api.sent[-1][0].key.flags & KEY_UP)
        self.assertFalse(self.runner.broken)

    def test_message_and_keyboard_return_after_revoke_never_success(self):
        with patch("client.platform.windows.input.paste.sleep"):
            for target in ("Edit", "Chrome_WidgetWin_1"):
                self.setup_device(target)
                self.api.after = self.clock.stop
                result = self.run_action("type", text="a", allow_paste=True)
                self.assertEqual((result.status, result.uncertain), ("unknown", 1))
                self.assertEqual(len(self.api.sent) + len(self.api.pastes), 1)
                self.assertEqual(self.api.board.result(), SNAPSHOT)


class ThreadedStop(IsolatedAsyncioTestCase):
    async def test_hotkey_stop_preempts_pending_and_distinguishes_inflight(self):
        for stage, expected in (("before", "cancelled"), ("after", "unknown")):
            with self.subTest(stage=stage):
                entered, finish = threading.Event(), threading.Event()

                def block():
                    entered.set()
                    finish.wait(2)

                api = Race()
                setattr(api, stage, block)
                ex = InputExecutor(GRANT, WindowsDevice(api=api), clock=frame_clock(), options=FULL)
                self.addAsyncCleanup(ex.aclose)
                ex.bind(frame(10), SCREEN)
                action = Action("op/1", 0, Basis("r", 0, frame(10)), "keydown",
                                '{"chords":[["a"]]}')
                ex.submit(action)
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                try:
                    ex.submit(replace(action, action_id="op/2", arguments_json='{"chords":[["b"]]}'))
                    await asyncio.wait_for(
                        asyncio.to_thread(ex.stop, Control(SCOPE, 0, "revoke")), 1)
                finally:
                    finish.set()
                await ex.aclose()
                statuses = {r.action_id: r.status async for r in ex.receipts()}
                self.assertEqual(statuses, {"op/1": expected, "op/2": "cancelled"})
                self.assertEqual(len(api.sent), 0 if stage == "before" else 2)
                self.assertFalse(ex.held)
                self.assertFalse(ex.cleanup_failed)
