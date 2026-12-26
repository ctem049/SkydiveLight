import asyncio
from dataclasses import replace
from threading import Event
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from client.platform.windows.capture import (
    BgraFrame, FullDesktop, Monitor, Window, WindowsCapture, current_rect, validate_capture_bounds,
)
from shared.events import Grant, Scope

GRANT = Grant(Scope("fixture", 2), True, True, False, False)


class ErrorScope(unittest.TestCase):
    def test_only_known_video_and_desktop_errors_are_transient(self):
        import client.platform
        from client.platform.windows.capture.device import _native_error

        class Transient(OSError):
            pass

        with patch.object(client.platform, "TransientCaptureError", Transient, create=True):
            for code in (0x887A0005, 0x887A0007, 0x800705B4):
                self.assertIsInstance(_native_error("skydivelight_video", code - 2**32), Transient)
                self.assertIsInstance(_native_error("skydivelight_monitor_excluding", code - 2**32), Transient)
                self.assertIs(type(_native_error("skydivelight_audio_for", code)), OSError)
                self.assertIs(type(_native_error("skydivelight_desktop", code)), OSError)
            for code in (0x800700AA, 0x800704D5, 0x80070015):
                self.assertIsInstance(_native_error("skydivelight_desktop", code), Transient)
                self.assertIs(type(_native_error("skydivelight_video", code)), OSError)
            for code in (0x80070005, 0x80070057, 0x887A0026, 0x80070578, 0x80004005):
                self.assertIs(type(_native_error("skydivelight_video", code)), OSError)
                self.assertIs(type(_native_error("skydivelight_desktop", code)), OSError)


class Source:
    def __init__(self):
        self.video_calls = []
        self.audio_calls = 0
        self.done = Event()

    def video(self, target, fps, stop, emit):
        self.video_calls.append((target, fps))
        for i in range(1, 101):
            emit(i, i * 1_000_000, BgraFrame(bytes([i]) * 8, (i, 5, i + 2, 6)))
        self.done.set()
        stop.wait(3)

    def audio(self, stop, emit):
        self.audio_calls += 1
        emit(1, perf_counter_ns(), bytes(1920))
        stop.wait(3)


class Streams(unittest.IsolatedAsyncioTestCase):
    def capture(self, target=Window(33), source=None, **kwargs):
        self.source = source or Source()
        cap = WindowsCapture(target, device=self.source, **kwargs)
        self.addCleanup(lambda: self.assertTrue(cap.join()))
        self.addCleanup(cap.stop)
        return cap

    async def test_unauthorized_never_opens_device(self):
        cap = self.capture()
        with self.assertRaises(PermissionError):
            await anext(cap.frames(replace(GRANT, video=False)))
        with self.assertRaises(PermissionError):
            await anext(cap.samples(replace(GRANT, audio=False)))
        self.assertEqual(self.source.video_calls, [])
        self.assertEqual(self.source.audio_calls, 0)
        with self.assertRaises(PermissionError):
            await anext(self.capture(None).frames(GRANT))
        self.assertEqual(self.source.video_calls, [])

    async def test_epoch_and_duplicate_reader_denied(self):
        cap = self.capture()
        stream = cap.samples(GRANT)
        await anext(stream)
        with self.assertRaises(RuntimeError):
            await anext(cap.samples(GRANT))
        with self.assertRaises(PermissionError):
            await anext(cap.frames(replace(GRANT, scope=Scope("fixture", 3))))
        await stream.aclose()

    async def test_slow_consumer_bounded_and_exact_geometry_only(self):
        cap = self.capture(video_queue=3, geometry_limit=2)
        frames = cap.frames(GRANT)
        first = asyncio.create_task(anext(frames))
        await asyncio.sleep(0)
        self.assertTrue(self.source.done.wait(1))
        items = [await first]
        while items[-1][0].seq != 100:
            items.append(await anext(frames))
        self.assertEqual(cap.dropped["video"] + len(items), 100)
        self.assertGreaterEqual(cap.dropped["video"], 96)
        ref, raw = items[-1]
        self.assertEqual(raw.data, bytes([100]) * 8)
        self.assertEqual(cap.rect_for(ref), (100, 5, 102, 6))
        self.assertIsNone(cap.rect_for(replace(ref, capture_id="different")))
        self.assertIsNone(cap.rect_for(items[0][0]))
        self.assertEqual(self.source.video_calls, [(Window(33), 30)])
        cap.stop()
        self.assertIsNone(cap.rect_for(ref))
        self.assertIsNone(await anext(frames, None))

    async def test_audio_toggle_and_off_loop_stop(self):
        cap = self.capture()
        video, audio = cap.frames(GRANT), cap.samples(GRANT)
        first, (_, a) = await asyncio.gather(anext(video), anext(audio))
        cap.stop_audio()
        other = cap.samples(GRANT)
        _, b = await anext(other)
        self.assertEqual((a.seq, b.seq), (1, 2))
        self.assertIsNone(await anext(audio, None))
        self.assertEqual(self.source.audio_calls, 2)
        self.assertEqual(cap.rect_for(first[0]), first[1].rect)
        reading = asyncio.create_task(anext(other, None))
        await asyncio.sleep(0)
        await asyncio.to_thread(cap.stop)
        self.assertIsNone(await asyncio.wait_for(reading, 1))
        self.assertIsNone(await anext(video, None))
        self.assertTrue(cap.join())
        with self.assertRaises(PermissionError):
            await anext(cap.samples(GRANT))

    async def test_bounded_audio_keeps_source_slots(self):
        class Burst(Source):
            def audio(self, stop, emit):
                for n in range(1, 101):
                    emit(n, n * 20_000_000, bytes(1920))

        cap = self.capture(source=Burst(), audio_queue=4)
        blocks = [block async for _, block in cap.samples(GRANT)]
        self.assertEqual(blocks[-1].seq, 100)
        self.assertEqual(len(blocks) + cap.dropped["audio"], 100)

    async def test_eviction_cannot_hide_hardware_gap(self):
        from client.media.av import PcmBlock
        release = Event()

        class Burst(Source):
            def audio(self, stop, emit):
                emit(1, 1, bytes(1920))
                if not release.wait(1):
                    raise AssertionError("no consumer")
                for n, flag in enumerate([1, 4, 0, 0], 2):
                    emit(n, n, PcmBlock(bytes(1920), n, flag))
                self.done.set()

        cap = self.capture(source=Burst(), audio_queue=2)
        async with asyncio.timeout(2):
            samples = cap.samples(GRANT)
            _, first = await anext(samples)
            release.set()
            self.assertTrue(await asyncio.to_thread(self.source.done.wait, 1))
            rest = [block async for _, block in samples]
        self.assertEqual([(b.seq, b.discontinuity) for b in (first, *rest)],
                         [(1, 0), (4, 5), (5, 0)])
        self.assertEqual(cap.dropped["audio"], 2)

    async def test_window_error_is_terminal_without_source_fallback(self):
        class Broken(Source):
            def video(self, target, fps, stop, emit):
                self.video_calls.append(target)
                raise OSError("target closed")

        cap = self.capture(source=Broken())
        with self.assertRaisesRegex(OSError, "target closed"):
            await anext(cap.frames(GRANT))
        self.assertEqual(self.source.video_calls, [Window(33)])

    async def test_cancel_pending_read_stops_native_wait(self):
        waiting = Event()
        left = Event()

        class Blocked(Source):
            def video(self, target, fps, stop, emit):
                with stop.interrupt(left.set):
                    waiting.set()
                    if not stop.is_set():
                        left.wait(3)

        cap = self.capture(source=Blocked())
        task = asyncio.create_task(anext(cap.frames(GRANT)))
        self.assertTrue(await asyncio.to_thread(waiting.wait, 1))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(left.is_set())
        self.assertTrue(cap.join())

    async def test_regressing_clock_fails_closed(self):
        class Broken(Source):
            def audio(self, stop, emit):
                emit(1, 1, bytes(1920))
                emit(2, 1, bytes(1920))

        cap = self.capture(source=Broken())
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            _ = [block async for block in cap.samples(GRANT)]


class Targets(unittest.TestCase):
    def test_native_surface_limits_by_target(self):
        validate_capture_bounds(((-9600, 0, 0, 1080), (0, 0, 9600, 1080)))
        validate_capture_bounds(((0, -19200, 1024, 0),))
        validate_capture_bounds(((0, 0, 16384, 16384),), full_desktop=False)
        with self.assertRaises(ValueError):
            validate_capture_bounds(((0, 0, 19200, 1080),), full_desktop=False)
        for width, height in ((65537, 200), (19200, 19200), (-10, 5)):
            with self.assertRaises(ValueError):
                validate_capture_bounds(((0, 0, width, height),))

    def test_explicit_target_required_and_no_unbounded_queue(self):
        for cls in (Monitor, Window):
            for handle in (0, -1, False, 1 << 64):
                with self.assertRaises(ValueError):
                    cls(handle)
        with self.assertRaises(TypeError):
            WindowsCapture("desktop")
        with self.assertRaises(ValueError):
            WindowsCapture(audio_queue=0)
        with self.assertRaises(ValueError):
            BgraFrame(b"123", (0, 0, 1, 1))

    def test_virtual_origin_and_missing_monitor(self):
        layout = ((Monitor(2), (0, 0, 1920, 1080)), (Monitor(5), (-800, -100, 0, 500)))
        with patch("client.platform.windows.capture.geometry.monitors", return_value=layout):
            self.assertEqual(current_rect(FullDesktop()), (-800, -100, 1920, 1080))
            self.assertEqual(current_rect(Monitor(5)), (-800, -100, 0, 500))
            with self.assertRaises(OSError):
                current_rect(Monitor(3))
