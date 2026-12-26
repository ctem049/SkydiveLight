"""Opt-in, non-activating test window. No desktop or microphone API is used."""

import asyncio
import ctypes as ct
from importlib.util import find_spec
import os
import sys
import time
import unittest
from ctypes import wintypes as wt
from queue import Queue
from threading import Event, Thread

from client.platform.windows.capture import Window, WindowsCapture, current_rect
from client.platform.windows.capture.geometry import physical_pixels
from shared.events import Grant, Scope


class Pattern:
    size = (320, 180)

    def rectangles(self, n):
        return (((0, 0, 120, 220), 0x2030E0), ((120, 0, 420, 220), 0xE04020),
                ((0, 0, (n % 100) + 5, 20), 0x28E030))

    def __init__(self):
        self.startup = Queue()
        self.resize = Event()
        self.close = Event()
        self.thread = Thread(target=self._paint, daemon=True)

    def _paint(self):
        try:
            with physical_pixels():
                self._window()
        except BaseException as error:
            self.startup.put(error)

    def _window(self):
        user = ct.WinDLL("user32", use_last_error=True)
        gdi = ct.WinDLL("gdi32", use_last_error=True)
        user.CreateWindowExW.restype = wt.HWND
        user.GetDC.restype = wt.HDC
        gdi.CreateSolidBrush.restype = wt.HBRUSH
        # WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW, WS_POPUP. Never request focus.
        handle = user.CreateWindowExW(0x08000080, "STATIC", "", 0x80000000,
                                      24, 24, *self.size, None, None, None, None)
        if not handle:
            raise ct.WinError(ct.get_last_error())
        window = wt.HWND(handle)
        try:
            user.ShowWindow(window, 4)  # SW_SHOWNOACTIVATE
            self.startup.put(handle)
            msg = wt.MSG()
            n, moved = 0, False
            while not self.close.is_set():
                while user.PeekMessageW(ct.byref(msg), window, 0, 0, 1):
                    user.DispatchMessageW(ct.byref(msg))
                if self.resize.is_set() and not moved:
                    if not user.SetWindowPos(window, None, 50, 40, 414, 212, 0x14):
                        raise ct.WinError(ct.get_last_error())
                    moved = True
                dc = user.GetDC(window)
                if not dc:
                    raise ct.WinError(ct.get_last_error())
                try:
                    # WGC can sample between fills. Keep both test colors stable during redraw.
                    for bounds, color in self.rectangles(n):
                        brush = wt.HBRUSH(gdi.CreateSolidBrush(color))
                        try:
                            user.FillRect(wt.HDC(dc), ct.byref(wt.RECT(*bounds)), brush)
                        finally:
                            gdi.DeleteObject(brush)
                finally:
                    user.ReleaseDC(window, wt.HDC(dc))
                n += 1
                self.close.wait(0.016)
        finally:
            user.DestroyWindow(window)


@unittest.skipUnless(sys.platform == "win32" and os.environ.get("SKYDIVELIGHT_TEST_WINDOW") == "1",
                     "requires explicit opt-in and the Windows native build")
class SingleWindow(unittest.IsolatedAsyncioTestCase):
    async def test_wgc_self_only(self):
        pattern = Pattern()
        pattern.thread.start()
        self.addCleanup(pattern.thread.join, 3)
        self.addCleanup(pattern.close.set)
        handle = await asyncio.to_thread(pattern.startup.get, True, 3)
        if isinstance(handle, BaseException):
            raise handle
        target = Window(handle)
        # Explicit local cancellation while the window remains alive, then
        # start a fresh grant on the same HWND. No other windows are selected.
        for epoch in (1, 2):
            prior = WindowsCapture(target, dll=os.getenv("SKYDIVELIGHT_TEST_CAPTURE_DLL"))
            self.addCleanup(prior.join)
            self.addCleanup(prior.stop)
            video = prior.frames(Grant(Scope("cancel", epoch), True, False, False, False))
            ref, _ = await asyncio.wait_for(anext(video), 5)
            prior.stop()
            self.assertTrue(await asyncio.to_thread(prior.join))
            self.assertIsNone(await anext(video, None))
            self.assertIsNone(prior.rect_for(ref))
        stream = WindowsCapture(target, dll=os.getenv("SKYDIVELIGHT_TEST_CAPTURE_DLL"))
        self.addCleanup(stream.join)
        self.addCleanup(stream.stop)
        frames = stream.frames(Grant(Scope("own-window", 1), True, False, False, False))
        seen, ages = set(), []
        for _ in range(12):
            ref, raw = await asyncio.wait_for(anext(frames), 5)
            ages.append((time.perf_counter_ns() - ref.captured_ns) / 1e6)
            self.assertEqual(raw.rect, current_rect(target))
            self.assertEqual(raw.rect, stream.rect_for(ref))
            self.assertEqual((ref.width, ref.height), (320, 180))
            for x, bgra in ((40, b"\x20\x30\xe0"), (220, b"\xe0\x40\x20")):
                p = (ref.width * 90 + x) * 4
                self.assertEqual(raw.data[p:p+3], bgra)
            seen.add(raw.data[10 * 320 * 4:10 * 320 * 4 + 440])
        self.assertGreater(len(seen), 1)
        self.assertTrue(all(0 <= age < 2000 for age in ages), ages)
        pattern.resize.set()
        for _ in range(10):
            previous = ref
            ref, raw = await asyncio.wait_for(anext(frames), 5)
            self.assertGreater(ref.seq, previous.seq)
            self.assertGreater(ref.captured_ns, previous.captured_ns)
            self.assertEqual(len(raw.data), ref.width * ref.height * 4)
            if (ref.width, ref.height) == (414, 212):
                break
        self.assertEqual((ref.width, ref.height), (414, 212))
        for x, bgra in ((40, b"\x20\x30\xe0"), (395, b"\xe0\x40\x20")):
            start = (ref.width * 90 + x) * 4
            self.assertEqual(raw.data[start:start+3], bgra)
        self.assertEqual(raw.rect, (50, 40, 464, 252))
        self.assertEqual(raw.rect, current_rect(target))
        print(f"WGC dynamic frames={len(ages)} unique={len(seen)} "
              f"ages_ms={[round(age, 2) for age in ages]} resized={raw.rect}")
        if find_spec("av"):
            import av
            from client.media.av import AvEncoder

            async def one_frame():
                yield ref, raw

            packet, = [v async for v in AvEncoder().video(one_frame())]
            self.assertEqual(packet.frame, ref)
            decoded, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
            self.assertEqual((decoded.width, decoded.height), (414, 212))
            rgb = decoded.reformat(format="rgb24").planes[0]
            start = rgb.line_size * 90 + 40 * 3
            r, g, b = bytes(rgb)[start:start + 3]
            self.assertTrue(r > 180 and max(g, b) < 80)
            print("self-window WGC -> Annex B -> RGB passed")
        pattern.close.set()
        with self.assertRaisesRegex(OSError, "skydivelight_video failed"):
            for _ in range(20):
                await asyncio.wait_for(anext(frames), 2)
        stream.stop()
        self.assertTrue(await asyncio.to_thread(stream.join))
