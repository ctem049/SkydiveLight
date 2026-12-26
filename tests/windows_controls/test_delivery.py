"""A23. Low-level hook correlation without loading any desktop library."""

import asyncio
import ctypes
import unittest
from unittest.mock import patch

from client.input import InputExecutor
from client.input.observations import metadata
from client.platform.windows.controls import WindowsControls
from client.platform.windows.controls._native import _Key, _Mouse
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.delivery import Delivery
from client.platform.windows.input.packets import TAG, mouse
from tests.windows_input.test_stream import FULL, SCREEN, click, packet
from tests.windows_input.test_submission import Race
from tests.server.fakes import frame_clock, GRANT, frame
from .test_thread import FakeAPI


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    def install(self, *, priority=True, callback=None):
        api = FakeAPI()
        self.control_events = []
        self.log = []
        self.api = Race()
        self.device = WindowsDevice(api=self.api)
        self.ex = InputExecutor(GRANT, self.device, clock=frame_clock(), options=FULL, observe=self.log.append)
        self.addAsyncCleanup(self.ex.aclose)
        self.ex.bind(frame(10), SCREEN)
        self.results = self.ex.receipts()
        ctrl = WindowsControls(self.control_events.append, priority,
                               on_injected=callback or self.device.observe_injected)
        self.addCleanup(ctrl.close)
        with patch.object(ctypes, "WinDLL", create=True, side_effect=AssertionError), patch(
                "client.platform.windows.controls.Win32", return_value=api):
            ctrl.start()
        return api

    async def execute(self, action, status="completed"):
        self.ex.submit(action)
        result = await asyncio.wait_for(anext(self.results), 2)
        self.assertEqual(result.status, status)
        return result

    async def test_late_out_of_order_duplicate_wrong_kind_and_other_injector(self):
        hooks = self.install()
        await self.execute(click(1))
        a, b = [p.mouse.extra for p, in self.api.sent]
        await self.execute(packet(2, text="私", delay_ms=0))
        c, d = [p.key.extra for p in self.api.sent[-1]]
        self.assertEqual(len({a, b, c, d}), 4)
        self.assertFalse({a, b, c, d} & {0, TAG})
        self.assertFalse(any(e.stage == "hook" for e in self.log))
        for token in (TAG, 0, a, d, d, c):
            self.assertEqual(hooks.send(13, 0x100, _Key(flags=16, extra=token)), 123)
        for token in (d, b, b, a):
            self.assertEqual(hooks.send(14, 0x200, _Mouse(flags=1, extra=token)), 123)
        await asyncio.sleep(0)
        seen = [e for e in self.log if e.stage == "hook"]
        self.assertEqual([e.action.action_id for e in seen], ["op/2"] * 2 + ["op/1"] * 2)
        self.assertTrue(all(e.accepted is None and e.requested is None and e.status == "observed"
                            and e.started_ns <= e.ended_ns for e in seen))
        self.assertTrue(all(e.action.arguments_json == "{}" for e in seen))
        self.assertNotIn("私", repr(self.log))
        self.assertEqual(self.control_events, [])

    async def test_hook_before_send_returns_does_not_block_and_never_proves_consumption(self):
        hooks = self.install()
        def during():
            for p in self.api.sent[-1]:
                hooks.send(14, 0x201, _Mouse(flags=1, extra=p.mouse.extra))
        self.api.after = during
        await self.execute(click(1))
        self.assertEqual([e.stage for e in self.log],
                         ["queued", "running", "hook", "submit", "hook", "submit", "finished"])
        self.assertEqual([e.accepted for e in self.log if e.stage == "submit"], [1, 1])

    async def test_rejected_packets_retired_and_physical_hotkeys_remain_private(self):
        hooks = self.install()
        self.api.counts = [0]
        await self.execute(click(1), "failed")
        token = self.api.sent[-1][0].mouse.extra
        hooks.send(14, 0x201, _Mouse(flags=1, extra=token))
        await self.execute(packet(2, text="A"))
        token = self.api.sent[-1][0].key.extra
        hooks.send(13, 0x100, _Key(vk=0x77, extra=token))
        await asyncio.sleep(0)
        self.assertFalse(any(e.stage == "hook" for e in self.log))
        self.assertEqual(self.control_events, ["pause"])

    async def test_no_added_mouse_hook_when_manual_priority_is_disabled(self):
        def fail(*args):
            raise ValueError("unavailable telemetry")
        hooks = self.install(priority=False, callback=fail)
        self.assertEqual(set(hooks.handlers), {13})
        self.assertEqual(hooks.send(13, 0x100, _Key(flags=16, extra=8)), 123)
        self.assertEqual(hooks.send(13, 0x100, _Key(vk=0x77)), 1)
        self.assertEqual(self.control_events, ["pause"])


class Bounded(unittest.TestCase):
    def test_aged_and_evicted_tickets_never_confirm(self):
        now = 0
        seen = []
        class Observer:
            post = staticmethod(seen.append)
        table = Delivery(Observer(), capacity=2, clock=lambda: now)
        a, b, c = mouse(2), mouse(4), mouse(2)
        for p in (a, b, c):
            table.submit((p,), metadata(click(1)), "button", "mouse_click", lambda: 1)
        table.observed("mouse", a.mouse.extra)
        self.assertFalse(seen)
        table.observed("mouse", b.mouse.extra)
        now = 2_000_000_001
        table.observed("mouse", c.mouse.extra)
        self.assertEqual(len(seen), 1)
        self.assertFalse(table._pending)
