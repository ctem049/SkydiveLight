"""Opt in only. WGC receives the exact HWND created by this test, no real input."""
import asyncio
from importlib.util import find_spec
import os
import sys
from time import perf_counter_ns
import unittest

from client.input import InputExecutor
from client.media.av import AvEncoder
from client.platform.windows.capture import Window, WindowsCapture, current_rect
from client.platform import Desktop as LocalDesktop
from client.session.live import LiveSession
from inference.api import ToolFragment
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.media.av import VideoDecoder
from server.observation.display import Display
from shared.events import Grant, Scope
from tests.integration.test_windows_session import Connection, Switch
from tests.windows_capture.test_window import Pattern
from tests.windows_input.fakes import Device


@unittest.skipUnless(sys.platform == "win32" and os.getenv("SKYDIVELIGHT_TEST_WINDOW") == "1"
                     and find_spec("av"), "requires opt-in WGC, a self-owned window and PyAV")
class WindowPath(unittest.IsolatedAsyncioTestCase):
    async def test_owned_hwnd_to_model_grid_and_recorded_click(self):
        pattern = Pattern()
        pattern.thread.start()
        self.addCleanup(pattern.thread.join, 3)
        self.addCleanup(pattern.close.set)
        hwnd = await asyncio.to_thread(pattern.startup.get, True, 3)
        if isinstance(hwnd, BaseException):
            raise hwnd
        grant = Grant(Scope("own-pattern", 1), video=True, audio=False, input=True, overlay=False)
        target = Window(hwnd)
        monitors = (current_rect(target),)
        capture = WindowsCapture(target, dll=os.getenv("SKYDIVELIGHT_TEST_CAPTURE_DLL"))
        link = Connection()
        display = Display(monitors)
        decoder = VideoDecoder(grant, display)
        device = Device()
        commands = Desktop(grant.scope, protocol=Structured())
        desktop = LocalDesktop(capture, AvEncoder(), InputExecutor(grant, device), Switch)

        async def connect(_):
            return link
        session = LiveSession(grant, desktop, monitors, opener=connect)
        job = asyncio.create_task(session.run(grant, link))
        ages, colors = [], set()
        try:
            async with asyncio.timeout(15):
                for i in range(15):
                    packet = await link.peer.video.queue.get()
                    frame = packet.frame
                    self.assertEqual(capture.rect_for(frame), monitors[0])
                    image = await decoder(packet)
                    ages.append((perf_counter_ns() - frame.captured_ns) / 1e6)
                    pixels = image.pixels
                    colors.add(pixels[25 * 1280 * 3:(25 * 1280 + 440) * 3])
                    y = 350 * 1280
                    self.assertGreater(pixels[(y + 130) * 3], 185)
                    self.assertGreater(pixels[(y + 1000) * 3 + 2], 185)
                    if i == 3:
                        basis = display.bind(frame, image)
                # An ordinary sequence of newer frames does not invalidate the original.
                fragment = ToolFragment("request", 0, basis.source.seq, "click", "click",
                                        "commit", 0, "", '{"x":640,"y":368}', None)
                click, = commands.plan(fragment, basis, grant, 0)
                link.commands.send(click)
                result = await link.peer.events.get()
                self.assertEqual(result.status, "completed")
                commands.record(result)
                self.assertFalse(commands.pending)
                x, y = display.point(640, 368)
                l, t, _, _ = monitors[0]
                self.assertEqual(device.events, [("move", l+x, t+y), ("down", 1), ("up", 1)])
                self.assertGreater(len(colors), 1)
                print(f"own HWND -> H264 -> RGB 15 frames, {len(colors)} markers, "
                      f"source-to-RGB ms {[round(t, 2) for t in ages]}, click on recording device")
        finally:
            session.revoke()
            await asyncio.wait_for(job, 4)
            self.assertTrue(await asyncio.to_thread(capture.join))
