"""Validate fixed Win32 packets and scope checks with an injected synthetic API."""

import ctypes
import unittest

from client.input import Refused, Uncertain
from shared.actions.keys import allowed_keys
from client.platform.windows.input import TAG, WindowsDevice
from client.platform.windows.input.packets import (
    EXTENDED, KEY_UP, SCANCODE, UNICODE, VK, Input, motion,
)
from client.platform.windows.input.paste import attempt


LEFT = (-1600, -120, 0, 780)
RIGHT = (0, 0, 1920, 1080)
WINDOW = (100, 200, 500, 400)


class API:
    def __init__(self):
        self.current = (10, 11, 12, 13, None)
        self.sent = []
        self.screen_rects = (LEFT, RIGHT)
        self.window_rect = WINDOW
        self.hit_root = 10
        self.physical = set()
        self.mapping = 0x1E
        self.pointer = (200, 300)
        self.counts = []

    def owner(self, hwnd):
        return self.current[1:3]

    def screens(self):
        return self.screen_rects

    def focus(self):
        return self.current

    def bounds(self, hwnd):
        return {self.window_rect}

    def cursor(self):
        return self.pointer

    def hit(self, pos):
        return self.hit_root

    def top(self, hwnd):
        return 10 if hwnd == 13 else hwnd

    def busy(self, vk):
        return vk in self.physical

    def scan(self, vk):
        return self.mapping

    def send(self, *packets, permit):
        permit()
        self.sent.append(packets)
        return self.counts.pop(0) if self.counts else len(packets)


class Windows(unittest.TestCase):
    def setUp(self):
        self.api = API()
        self.device = WindowsDevice(api=self.api)
        self.device.bind_submit(lambda: None)

    def test_abi_pair_and_exact_original_release_even_after_layout_change(self):
        self.assertFalse(self.api.sent)
        self.assertEqual(ctypes.sizeof(Input), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
        self.assertEqual(set(VK), allowed_keys("windows"))
        self.device.down("a")
        self.api.mapping = 0x2D
        self.device.up("a")
        for batch, flags in zip(self.api.sent, (0, KEY_UP), strict=True):
            packet, = batch
            self.assertEqual(packet.kind, 1)
            k = packet.key
            self.assertEqual((k.vk, k.scan, k.flags, k.extra), (65, 0x1E, flags, TAG))
        with self.assertRaises(Refused):
            self.device.up("a")
        self.assertEqual(len(self.api.sent), 2)

    def test_extended_scan_navigation_paired_vk_and_unmapped_fallback(self):
        for mode, key, mapped, vk, scan, flags in (
                ("paired", "Left", 0xE04B, 37, 75, EXTENDED),
                ("scan", "Left", 75, 0, 75, EXTENDED | SCANCODE),
                ("vk", "Left", 75, 37, 0, EXTENDED),
                ("navigation", "space", 57, 0, 57, SCANCODE),
                ("navigation", "a", 30, 65, 0, 0),
                ("scan", "a", 0, 65, 0, 0),
                ("paired", "KP_Enter", 28, 13, 28, EXTENDED),
                ("paired", "Control_R", 0xE01D, 163, 29, EXTENDED)):
            with self.subTest(mode=mode, key=key):
                device = WindowsDevice(api=self.api, mapping=mode)
                device.bind_submit(lambda: None)
                self.api.mapping = mapped
                device.down(key)
                device.up(key)
                k = self.api.sent[-2][0].key
                self.assertEqual((k.vk, k.scan, k.flags), (vk, scan, flags))

    def test_utf16_partial_pair_finishes_only_own_down(self):
        self.device.text("😀")
        sent, = self.api.sent
        self.assertEqual([p.key.scan for p in sent], [0xD83D] * 2 + [0xDE00] * 2)
        self.assertEqual([p.key.flags for p in sent], [UNICODE, UNICODE | KEY_UP] * 2)
        self.api.counts = [3]
        with self.assertRaises(Uncertain):
            self.device.text("😀")
        up, = self.api.sent[-1]
        self.assertEqual((up.key.flags, up.key.scan), (UNICODE | KEY_UP, 0xDE00))
        self.api.counts = [0]
        with self.assertRaises(Refused):
            self.device.text("甲")
        self.assertEqual(len(self.api.sent), 4)

    def test_virtual_desktop_absolute_position_and_unsigned_wheel(self):
        d = self.device
        for point in ((-1600, -120), (1919, 1079), (-1, 779)):
            d.check(self.api.screens(), "move", point)
            self.api.pointer = point
            d.move(*point)
            m = self.api.sent[-1][0].mouse
            self.assertEqual((m.x * 3520 // 65536 - 1600, m.y * 1200 // 65536 - 120), point)
            self.assertEqual(m.flags & 0xC001, 0xC001)
        d.scroll("down")
        d.scroll("right")
        self.assertEqual(self.api.sent[-2][0].mouse.data, 2**32 - 120)
        self.assertEqual(self.api.sent[-1][0].mouse.flags, 0x1000)
        with self.assertRaises(Refused):
            motion(1920, 10, RIGHT)

    def test_restricted_targets_still_require_exact_position(self):
        for device, bounds in ((WindowsDevice(hwnd=10, api=self.api), WINDOW),
                               (WindowsDevice(monitor=RIGHT, api=self.api), RIGHT)):
            with self.subTest(bounds=bounds):
                device.bind_submit(lambda: None)
                device.check((bounds,), "move", (201, 300))
                self.api.pointer = (200, 300)
                with self.assertRaises(Uncertain):
                    device.move(201, 300)
                self.api.pointer = (201, 300)
                device.move(201, 300)

    def test_real_desktop_scope_cannot_expand_or_retarget(self):
        d = self.device
        d.check((LEFT, RIGHT), "key")
        with self.assertRaises(Refused):
            d.check((LEFT,), "key")
        self.api.screen_rects = (RIGHT,)
        with self.assertRaises(Refused):
            d.check((LEFT, RIGHT), "key")
        monitor = WindowsDevice(monitor=RIGHT, api=self.api)
        monitor.check((RIGHT,), "key")
        monitor.check((RIGHT,), "button")
        self.api.pointer = (-20, 20)
        with self.assertRaises(Refused):
            monitor.check((RIGHT,), "button")
        self.api.window_rect = (-200, 0, 200, 300)
        with self.assertRaises(Refused):
            monitor.check((RIGHT,), "key")
        self.assertFalse(self.api.sent)

    def test_window_scope_rejects_focus_hit_identity_and_bounds_changes(self):
        d = WindowsDevice(hwnd=10, api=self.api)
        d.check((WINDOW,), "type")
        d.check((WINDOW,), "button")
        with self.assertRaises(Refused):
            d.check((LEFT, RIGHT), "move", (200, 300))
        for state in ((10, 11, 12, None, None), (15, 11, 12, 13, None), (10, 1, 12, 13, None),
                      (10, 11, 8, 13, None), (10, 11, 12, 15, None),
                      (10, 11, 12, 13, 15)):
            self.api.current = state
            with self.assertRaises(Refused):
                d.check((WINDOW,), "key")
        self.api.current = (10, 11, 12, 13, None)
        self.api.hit_root = 15
        with self.assertRaises(Refused):
            d.check((WINDOW,), "move", (200, 300))
        self.api.window_rect = (200, 200, 600, 400)
        with self.assertRaises(Refused):
            d.check((WINDOW,), "type")
        self.assertFalse(self.api.sent)

    def test_refused_or_already_held_down_cannot_create_release(self):
        self.api.physical = {65, 1, 164}
        for key in ("a", 1):
            with self.assertRaises(Refused):
                self.device.down(key)
            with self.assertRaises(Refused):
                self.device.up(key)
        with self.assertRaises(Refused):
            self.device.check(self.api.screens(), "type")
        self.assertFalse(self.api.sent)
        self.api.physical.clear()
        self.api.counts = [0]
        with self.assertRaises(Refused):
            self.device.down("a")
        with self.assertRaises(Refused):
            self.device.up("a")
        self.assertEqual(len(self.api.sent), 1)


class Board:
    def __init__(self):
        self.current = None
        self.calls = 0

    def stage(self, text):
        if self.current is not None:
            return None
        self.current = "temporary"
        return 10

    def owns(self, token):
        return self.current == "temporary" and token == 10

    def deliver(self):
        self.calls += 1

    def restore(self, token):
        if self.owns(token):
            self.current = None


class Clipboard(unittest.TestCase):
    def test_empty_only_and_restore(self):
        board = Board()
        self.assertTrue(attempt(board, "合成", lambda: None))
        self.assertIsNone(board.current)
        board.current = "user content"
        self.assertFalse(attempt(board, "合成", lambda: None))
        self.assertEqual((board.current, board.calls), ("user content", 1))

    def test_interrupted_guard_and_concurrent_copy(self):
        board = Board()

        def guard():
            if board.current:
                raise Refused

        with self.assertRaises(Refused):
            attempt(board, "合成", guard)
        self.assertIsNone(board.current)

        def replace():
            if board.current:
                board.current = "new copy"

        with self.assertRaises(Uncertain):
            attempt(board, "合成", replace)
        self.assertEqual((board.calls, board.current), (0, "new copy"))

    def test_unknown_paste_still_restores(self):
        board = Board()

        def timeout():
            raise Uncertain

        board.deliver = timeout
        with self.assertRaises(Uncertain):
            attempt(board, "合成", lambda: None)
        self.assertIsNone(board.current)
