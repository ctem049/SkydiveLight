"""Local refusal handling with synthetic Win32 calls."""
import asyncio
import unittest

from client.input import InputExecutor, Refused
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.native import Native
from server.actions.desktop import Desktop
from tests.server.fakes import frame_clock, GRANT, SCOPE, view
from tests.server.test_live import EXTENDED
from tests.windows_input.test_experience import Exercise, action
from tests.windows_input.test_windows import API, VK
from .test_js_stream import part
from .test_timed_actions import PROFILE, SCREEN, TIMED, commands, fragment


class LocalChecks(Exercise):
    async def test_native_query_errors_and_redaction(self):
        self.make()
        # Exercise the native query logic without loading user32 or querying a real window.
        stub = object.__new__(Native)
        self.api.focus = stub.focus
        stub.foreground = lambda: None
        stub.identity = lambda *_: 0
        stub.info = lambda *_: 0
        await self.execute(action(1, "click", button=1), "failed")
        stub.foreground = lambda: 10
        await self.execute(action(2, "click", button=1), "failed")
        stub.owner = lambda _: (11, 12)
        await self.execute(action(3, "click", button=1), "failed")

        def opaque_failure():
            raise Refused("private-exception-detail")

        self.api.focus = opaque_failure
        await self.execute(action(4, "click", button=1), "failed")
        reasons = ["no_foreground", "owner_query", "focus_query", "device_refused"]
        for n, reason in enumerate(reasons, 1):
            event, = self.events(n, "refusal")
            self.assertEqual((event.reason, event.operation), (reason, "click"))
            self.assertEqual(self.events(n, "finished")[0].reason, reason)
        self.assertFalse(self.api.sent)
        self.assertNotIn("private-exception-detail", repr(self.log))

    async def test_logging_failure_never_allows_or_retries_a_click(self):
        def broken(_):
            raise RuntimeError

        for observer in (None, broken):
            self.make(observer=observer)
            self.api.physical = {91}
            result = await self.execute(action(1, "click", button=1), "failed")
            self.assertEqual(result.reason, "system key held")
            self.api.physical.clear()
            await self.execute(action(2, "click", button=1))
            self.assertEqual(len(self.api.sent), 2)
            await self.ex.aclose()


class OrderedClicks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.api = API()
        self.api.screen_rects = SCREEN
        self.api.pointer = (SCREEN[0][0] + 10, SCREEN[0][1] + 10)
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        self.events = []
        self.executor = InputExecutor(GRANT, WindowsDevice(api=self.api), clock=frame_clock(),
                                      options=TIMED, observe=self.events.append)
        self.addAsyncCleanup(self.executor.aclose)
        self.executor.bind(view(10).source, SCREEN)
        self.results = self.executor.receipts()

    def send(self, event):
        item, = commands(self.desk, event)
        self.desk.dispatched(item)
        self.executor.submit(item)

    async def result(self):
        result = await asyncio.wait_for(anext(self.results), 2)
        self.desk.record(result)
        return result.status

    async def test_refusal_before_move_vs_partial_vs_os_rejection(self):
        for n, (keys, why, op, status, calls) in enumerate((
                ({VK["Alt_L"]}, "modifier_busy", "move", "failed", 0),
                ({91}, "system_busy", "move", "failed", 0),
                (set(), "layout_changed", "move", "failed", 0),
                ({1}, "button_busy", "down", "partial", 1),
                (set(), "os_rejected", "move", "failed", 1),
                ({65}, None, None, "completed", 3))):
            with self.subTest(why=why):
                self.api.physical = keys
                self.api.screen_rects = ((0, 0, 22, 22),) if why == "layout_changed" else SCREEN
                self.api.counts = [0] if why == "os_rejected" else []
                self.api.sent.clear()
                self.events.clear()
                self.send(fragment("click(80,100)", str(n)))
                self.assertEqual(await self.result(), status)
                self.assertEqual(len(self.api.sent), calls)
                self.assertEqual([(e.reason, e.operation) for e in self.events if e.stage == "refusal"],
                                 [(why, op)] if why else [])

    async def test_executor_distinguishes_initial_failure_from_skipped_siblings(self):
        self.api.physical = {91}
        source = ""
        for statement in ("click(80,100)", ";key('Return')", ";click(50,70)"):
            self.send(part(statement, len(source)))
            source += statement
        self.assertEqual([await self.result() for _ in range(3)], ["failed", "not_sent", "not_sent"])
        self.assertFalse(self.api.sent)
