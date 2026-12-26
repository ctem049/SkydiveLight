"""Exercise a real executor and synthetic native APIs without sending input to Windows."""
import asyncio
from dataclasses import replace
import unittest

from client.app import SessionView, session_summary
from tests.server.fakes import frame_clock
from client.input import InputExecutor, Refused
from client.input.contract import Binding, Refusal
from client.input.geometry import relative_target
from client.input.reasons import REFUSALS, localized, refusal_reason
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.packets import MOVE, NO_COALESCE
from server.actions.desktop import Desktop
from shared.wire import decode, encode
from tests.windows_input.test_windows import API, LEFT
from .test_timed_actions import (EXTENDED, GRANT, PROFILE, SCREEN, SCOPE, TIMED,
                                 Device, commands, fragment, view)


class Relative(unittest.TestCase):
    def test_first_edge_even_with_a_second_authorized_monitor_beyond_a_hole(self):
        atlas = Binding(None, ((-100, 0, 0, 100), (10, 0, 110, 100)), (-100, 0))
        self.assertEqual(relative_target(atlas, (-10, 30), (50, 0)), ((-1, 30), True))
        self.assertEqual(relative_target(atlas, (-10, 30), (-500, -500)), ((-40, 0), True))
        self.assertEqual(relative_target(atlas, (-100, 0), (-5, 0)), ((-100, 0), True))
        adjacent = replace(atlas, monitors=((-100, 0, 0, 100), (0, 0, 110, 100)))
        self.assertEqual(relative_target(adjacent, (-10, 30), (50, 0)), ((40, 30), False))
        with self.assertRaises(Refused):
            relative_target(atlas, (3, 30), (-5, 0))

    def test_fps_packet_only_with_desktop_grant(self):
        api = API()
        for scope in (dict(hwnd=10), dict(monitor=LEFT)):
            device = WindowsDevice(api=api, **scope)
            device.bind_submit(lambda: None)
            self.assertFalse(device.move_relative(-7, 6))
        self.assertFalse(api.sent)
        device = WindowsDevice(api=api)
        with self.assertRaises(Refused):
            device.move_relative(-7, 6)
        device.bind_submit(lambda: None)
        self.assertTrue(device.move_relative(-7, 6))
        (packet,), = api.sent
        self.assertEqual((packet.mouse.x, packet.mouse.y, packet.mouse.flags), (-7, 6, MOVE | NO_COALESCE))

    def test_reason_coverage(self):
        self.assertEqual(set(REFUSALS), {*Refusal, Refused().code})
        for code in Refusal:
            reason = refusal_reason(Refused(code))
            self.assertEqual(localized(reason, lambda zh, en: en), reason)
            self.assertNotEqual(localized(reason, lambda zh, en: zh), reason)


class Session(unittest.IsolatedAsyncioTestCase):
    async def test_clipping_is_success_with_detail_and_game_mode_uses_delta(self):
        for game in (False, True):
            device = Device()
            native = []
            device.move_relative = lambda x, y: native.append((x, y)) or True
            device.pointer = (-4, 50)
            ex = InputExecutor(GRANT, device, clock=frame_clock(), options=replace(TIMED, game_mode=game))
            self.addAsyncCleanup(ex.aclose)
            ex.bind(view(10).source, SCREEN)
            desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
            replies = ex.receipts()
            for index in range(2):
                action, = commands(desk, fragment("moveBy(10,0)", str(index)))
                ex.submit(decode(encode(action)))
                receipt = decode(encode(await asyncio.wait_for(anext(replies), 2)))
                desk.record(receipt)
                self.assertEqual(receipt.status, "completed")
                if game:
                    self.assertEqual(native[-1], (20, 0))
                    self.assertFalse(receipt.reason)
                else:
                    self.assertIn("edge", receipt.reason)
                    self.assertFalse(native)
                    self.assertEqual(device.pointer, (-1, 50))
            self.assertEqual(len(device.events), 0 if game else 1)

    async def test_timed_refusal_reaches_both_languages_without_device_input(self):
        device = Device()
        executor = InputExecutor(GRANT, device, clock=frame_clock(), options=TIMED)
        self.addAsyncCleanup(executor.aclose)
        executor.bind(view(10).source, SCREEN)
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        action, = commands(desk, fragment("up('w')"))
        executor.submit(decode(encode(action)))
        receipt = await asyncio.wait_for(anext(executor.receipts()), 2)
        self.assertEqual(receipt.status, "not_sent")
        self.assertFalse(device.events)
        display = SessionView(GRANT)
        display.update(input_issue=receipt.status, input_reason=receipt.reason)
        self.assertIn("control not held by this session", session_summary(False, GRANT, display.snapshot(), 0)[1])
        self.assertIn("助手未持有该键", session_summary(True, GRANT, display.snapshot(), 0)[1])
