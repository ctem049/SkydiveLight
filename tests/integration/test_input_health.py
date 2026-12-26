"""Admission, callback evidence and recovery without real desktop access."""
import asyncio
import unittest
from threading import Event
from unittest.mock import patch

from client.input import InputExecutor
from client.input.contract import Binding, decode
from client.input.reasons import localized
from client.input.runner import Job, Runner
from client.input.scheduler import Scheduler
from client.input.stream import Work
from client.platform.windows.controls import WindowsControls
from client.platform.windows.controls._native import _Key
from client.platform.windows.input import WindowsDevice
from server.actions.desktop import Desktop
from shared.wire import decode as unpack, encode
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame, view
from tests.server.test_live import EXTENDED
from tests.windows_controls.test_thread import FakeAPI
from tests.windows_input.fakes import Device
from tests.windows_input.test_stream import SCREEN, click, packet
from tests.windows_input.test_submission import Race
from .test_js_stream import part
from .test_timed_actions import PROFILE, TIMED, commands, fragment


class Backlog(unittest.TestCase):
    def setup_clock(self, limit=500):
        self.now = 0
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        self.target = Device()
        self.done, self.started = [], []
        clock = lambda: self.now
        runner = Runner(self.target, TIMED, lambda *_: None, lambda *_: None, clock=clock)
        self.scheduler = Scheduler(runner, lambda _, r: self.done.append(unpack(encode(r))),
                                   clock=clock, same_key_wait_ms=limit,
                                   on_start=lambda w, _: self.started.append(w.job.action.action_id))
        self.addCleanup(self.scheduler.cancel, "cleanup")
        self.binding = Binding.make(view(10).source, SCREEN)

    def submit(self, code, cid):
        a, = commands(self.desk, fragment(code, cid))
        steps = decode(a, self.binding, TIMED)
        self.scheduler.submit(Work(Job(a, self.binding, steps, 0)))
        self.scheduler.poll()
        return a.action_id

    def test_limit_is_strict_and_not_an_early_running_event(self):
        self.setup_clock()
        first = self.submit("key('d',2500)", "first")
        self.now = 1_999_000_000
        for i in range(8):
            refused = self.submit("key('d',2500)", str(i))
            result = self.done[-1]
            self.assertEqual((result.action_id, result.status), (refused, "not_sent"))
            self.assertIn("501 ms exceeds 500 ms", result.reason)
            self.assertIn("501", localized(result.reason, lambda zh, en: zh))
        self.now += 1_000_000
        accepted = self.submit("key('d',150)", "boundary")
        other = self.submit("key('s',50)", "other")
        self.assertEqual(self.started, [first, other])
        self.now = 2_500_000_000
        while self.scheduler.remaining() == 0:
            self.scheduler.poll()
        self.assertEqual(self.started, [first, other, accepted])
        self.assertEqual(self.target.events.count(("down", "d")), 2)

    def test_explicit_clock_and_one_script_are_preserved(self):
        self.setup_clock()
        self.submit("key('d',1200)", "first")
        self.submit("key('d',150,{at:1500})", "scheduled")
        self.assertFalse(self.done)
        self.now = 1_500_000_000
        for _ in range(2):
            self.scheduler.poll()
        self.assertEqual(self.target.events, [("down", "d"), ("up", "d"), ("down", "d")])
        self.setup_clock()
        self.submit("group(() => { key('d',1200); key('d',150); })", "group")
        self.now = 1_200_000_000
        for _ in range(2):
            self.scheduler.poll()
        self.assertEqual(self.target.events, [("down", "d"), ("up", "d"), ("down", "d")])

    def test_explicit_release_and_limit_off(self):
        for limit in (None, 500):
            self.setup_clock(limit)
            self.submit("key('d',2000)", "first")
            if limit is None:
                self.submit("key('d',2000)", "second")
            self.assertFalse(self.done)
            self.submit("up('d')", "release")
            self.assertEqual(self.target.events, [("down", "d"), ("up", "d")])
            self.assertEqual(len(self.scheduler.queue), 2 if limit is None else 0)


class ReplacingAPI(FakeAPI):
    def __init__(self):
        super().__init__()
        self.kinds = []
        self.replaced = Event()

    def install(self, kind, *args):
        self.kinds.append(kind)
        return super().install(100 + len(self.kinds), *args)

    def remove(self, handle):
        ok = super().remove(handle)
        if handle == 101:
            self.replaced.set()
        return ok


class KeyboardEvidence(unittest.IsolatedAsyncioTestCase):
    def connect(self, traced=False):
        self.refresh = Event()
        self.win = Race()
        self.device = WindowsDevice(api=self.win, refresh_keyboard=self.refresh)
        self.log = []
        self.executor = InputExecutor(GRANT, self.device, clock=frame_clock(), options=TIMED, manual_priority=False,
                                      observe=self.log.append if traced else None)
        self.addAsyncCleanup(self.executor.aclose)
        self.executor.bind(frame(10), SCREEN)
        self.reports = self.executor.receipts()

    async def next(self):
        return unpack(encode(await asyncio.wait_for(anext(self.reports), 2)))

    async def test_missing_keyboard_replaces_only_keyboard_without_replay_or_trace(self):
        self.connect()
        api = ReplacingAPI()
        controls = WindowsControls(self.fail, False, on_injected=self.device.observe_injected,
                                   refresh_keyboard=self.refresh)
        with patch("client.platform.windows.controls.Win32", return_value=api):
            controls.start()
        self.addCleanup(controls.close)
        action = packet(1, text="a", delay_ms=0)
        self.executor.submit(action)
        result = await self.next()
        self.assertEqual((result.status, result.confirmed, result.uncertain), ("unknown", 0, 1))
        self.assertIn("missing system callback", result.reason)
        self.assertTrue(await asyncio.to_thread(api.replaced.wait, 1))
        self.assertEqual(api.kinds, [13, 13])
        self.executor.submit(action)
        self.assertEqual(await self.next(), result)
        self.assertEqual(len(self.win.sent), 1)

        def acknowledge():
            for p in self.win.sent[-1]:
                api.send(102, 0x100, _Key(flags=16, extra=p.key.extra))

        self.win.after = acknowledge
        self.executor.submit(packet(2, text="b", delay_ms=0))
        self.assertEqual((await self.next()).status, "completed")
        self.assertEqual(len(self.win.sent), 2)
        self.assertFalse(self.refresh.is_set())

    async def test_refresh_failure_revokes_instead_of_continuing_without_hotkeys(self):
        api = ReplacingAPI()
        events = []
        refresh = Event()
        ctrl = WindowsControls(events.append, False, refresh_keyboard=refresh)
        with patch("client.platform.windows.controls.Win32", return_value=api):
            ctrl.start()
        self.addCleanup(ctrl.close)
        api.fail_install = 102
        refresh.set()
        self.assertTrue(await asyncio.to_thread(api.replaced.wait, 1))
        self.assertEqual(events, ["revoke"])
        self.assertFalse(api.handlers)

    async def test_mouse_does_not_require_evidence_and_late_keyboard_is_accepted(self):
        self.connect(traced=True)
        loop = asyncio.get_running_loop()

        def acknowledge():
            for p in self.win.sent[-1]:
                if p.kind:
                    loop.call_soon_threadsafe(self.device.observe_injected, "keyboard", p.key.extra)

        self.win.after = acknowledge
        self.executor.submit(packet(1, text="a", delay_ms=0))
        self.assertEqual((await self.next()).status, "completed")
        self.executor.submit(click(2))
        self.assertEqual((await self.next()).status, "completed")
        self.assertFalse(self.refresh.is_set())

    async def test_independent_backlog_not_sent_with_input_lane_still_usable(self):
        self.connect()
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        long, = commands(desk, fragment("key('d',2500)", "held"))
        new, = commands(desk, fragment("key('d',150)", "new"))
        self.executor.submit(long)
        self.executor.submit(new)
        refusal = await self.next()
        self.assertEqual((refusal.action_id, refusal.status), (new.action_id, "not_sent"))
        self.assertIn("exceeds 500 ms", refusal.reason)
        pointer, = commands(desk, fragment("click(80,100,{hold:50})", "independent"))
        self.executor.submit(pointer)
        self.assertEqual((await self.next()).status, "completed")
        self.assertEqual(sum(bool(p.kind) for batch in self.win.sent for p in batch), 1)

    async def test_unknown_prefix_blocks_only_dependent_return(self):
        self.connect()
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        code = "type('x')"
        for event in (part(code), part(";key('Return')", len(code))):
            for action in commands(desk, event):
                self.executor.submit(action)
        self.assertEqual((await self.next()).status, "unknown")
        self.assertEqual((await self.next()).status, "not_sent")
        self.assertEqual(len(self.win.sent), 1)
        self.executor.submit(click(3))
        self.assertEqual((await self.next()).status, "completed")

    async def test_silent_key_does_not_stall_other_keys_or_claim_success(self):
        self.connect(traced=True)
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        actions = [next(commands(desk, fragment("key('d',45)", str(i)))) for i in range(2)]
        for action in actions:
            self.executor.submit(action)
        for action in actions:
            r = await self.next()
            self.assertEqual((r.action_id, r.status, r.uncertain), (action.action_id, "unknown", 1))
        self.assertEqual(len(self.win.sent), 4)
        self.assertTrue(self.refresh.is_set())
        self.assertFalse(self.device._releases)
