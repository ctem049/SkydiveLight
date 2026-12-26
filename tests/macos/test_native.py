"""Independent opt-ins for local display encoding and interactive board input."""
import asyncio
import os
from secrets import randbits
import sys
import unittest
from contextlib import aclosing

from client.app.macos.session import focus_selected_window
from client.platform.macos.geometry import Target, windows
from client.platform.macos.capture import Capture
from client.platform.macos.input import MacDevice
from client.media.av import AvEncoder
from shared.events import Grant, Scope


@unittest.skipUnless(sys.platform == "darwin" and os.getenv("SKYDIVELIGHT_TEST_MAC_DISPLAY") == "1",
                     "requires explicit permission to read the main display locally")
class NativeDisplay(unittest.IsolatedAsyncioTestCase):
    async def test_no_visible_panel(self):
        import AppKit
        import Quartz
        from client.platform.macos.geometry import displays
        AppKit.NSApplication.sharedApplication()
        if not Quartz.CGPreflightScreenCaptureAccess():
            self.skipTest("screen recording access not granted")
        grant = Grant(Scope("display-test", 1), True, False, False, False)
        target = Target("display", (displays()[0],))
        cap = Capture(grant, target, 12, None)
        encoder = AvEncoder(video_codec="libx264", fps=12)
        try:
            async with aclosing(cap.frames(grant)) as frames, aclosing(encoder.video(frames)) as packets:
                packet = await asyncio.wait_for(anext(packets), 9)
                self.assertEqual((packet.frame.width, packet.frame.height), target.rect[2:])
                self.assertTrue(len(packet.data) > 0)
        finally:
            cap.stop()


@unittest.skipUnless(sys.platform == "darwin" and os.getenv("SKYDIVELIGHT_TEST_MAC_WINDOW") == "1",
                     "requires a local macOS test window")
class Native(unittest.IsolatedAsyncioTestCase):
    async def test_board(self):
        import AppKit
        AppKit.NSApplication.sharedApplication()
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        marker = randbits(61) | 1
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-m", "tests.macos.board", str(marker), stdout=asyncio.subprocess.PIPE)
        d = cap = stream = None
        try:
            ident = int(await asyncio.wait_for(child.stdout.readline(), 8))
            # The WindowServer may not have made the new application visible yet.
            async with asyncio.timeout(6):
                while True:
                    AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(.02))
                    item = next((s for s in windows() if s.pid == child.pid and s.identifier == ident), None)
                    if item:
                        break
                    await asyncio.sleep(.08)
            target = Target("window", (item,))
            grant = Grant(Scope("board", 1), True, False, True, False)
            cap = Capture(grant, target, 30, None, cursor=False)
            # Keep the titled window shared through the input checks. Closing
            # capture first removes the system's frontmost sharing indicator.
            stream = cap.frames(grant)
            frame, bgra = await anext(stream)
            self.assertEqual(target.rect[2:], (frame.width, frame.height))
            pixel = 4 * (frame.width * (frame.height // 2) + frame.width // 2)
            self.assertGreater(bgra.data[pixel], bgra.data[pixel + 2])
            newer, _ = await anext(stream)
            self.assertGreater(newer.captured_ns, frame.captured_ns)
            self.assertTrue(focus_selected_window(target))
            d = MacDevice(target, marker)
            d.bind_submit(lambda: self.assertIsNone(child.returncode))
            for _ in range(30):
                AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(.02))
                if workspace.frontmostApplication().processIdentifier() == child.pid:
                    break
            x, y = item.bounds[0], item.bounds[3] - 360
            monitors = (item.bounds,)
            for kind, arg in [("move", (x+150, y+160)), ("down", 1), ("up", 1), ("down", 1),
                              ("move", (x+490, y+160)), ("up", 1), ("scroll", "up"), ("scroll", "down"),
                              ("scroll", "left"), ("scroll", "right")]:
                if kind == "scroll":
                    await asyncio.sleep(.4)
                d.check(monitors, kind if kind in ("move", "scroll") else "button", arg if kind == "move" else None)
                getattr(d, kind)(*(arg if kind == "move" else (arg,)))
                await asyncio.sleep(.08)
            for char in "Hello Mac中文鲸":
                d.check(monitors, "type", None)
                d.text(char)
                await asyncio.sleep(.025)
            await asyncio.sleep(.25)
            self.assertFalse(d.held)
        finally:
            if cap:
                cap.stop()
            if stream:
                await stream.aclose()
            if d and 1 in d.held:
                d.up(1)
            if child.returncode is None:
                child.terminate()
            output, _ = await child.communicate()
        lines = output.decode().splitlines()
        self.assertEqual(lines[:5], ["down 150 160", "up 150 160", "down 150 160",
                                     "drag 490 160", "up 490 160"], lines)
        expected = []
        for y, x in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            expected.extend([f"scroll {AppKit.NSEventPhaseBegan} {y} {x}", f"scroll {AppKit.NSEventPhaseEnded} 0 0"])
        self.assertEqual(lines[5:13], expected)
        self.assertEqual("".join(t[5:] for t in lines[13:]), "Hello Mac中文鲸")
