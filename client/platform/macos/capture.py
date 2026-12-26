"""Capture from a fixed set of independent ScreenCaptureKit streams."""
import asyncio
import ctypes as c
from threading import Lock
from time import perf_counter_ns
from uuid import uuid4

from client.defaults import SHOW_CURSOR
from client.capture import BLOCK_BYTES, BLOCK_NS, PCM_RATE, BgraFrame, PcmBlock
from client.capture.clock import CaptureClock
from client.input.contract import TargetChanged
from shared.events import FrameRef
from .bridge import native
from .geometry import FrameMaps


class StreamStartError(OSError):
    """ScreenCaptureKit failed to initialize the selected stream."""


class StreamStoppedError(OSError):
    """The system stopped or suspended the stream."""


class FrameSizeError(OSError):
    """The pixel buffer no longer matches the authorized source."""


# Media.swift returns negative codes from skydivelight_read_at. The session reports
# only the exception class to the UI, never a window name or arbitrary error text.
_FAILURES = {-2: PermissionError, -3: TargetChanged, -4: StreamStartError,
             -5: StreamStoppedError, -6: FrameSizeError}

# The RTC sender floors capture time to a 48 kHz clock. Advancing by a
# nanosecond can still produce the same RTP timestamp for two distinct slots.
_AUDIO_TICK_NS = (1_000_000_000 + PCM_RATE - 1) // PCM_RATE


class Capture:
    def __init__(self, grant, target, fps, microphone, cursor=SHOW_CURSOR, *, api=None, frames=None):
        self.grant, self.target, self.fps = grant, target, fps
        self.microphone, self.cursor = microphone, cursor
        self.api = api or native()
        self.mapping = frames or FrameMaps(target)
        # Both native tracks use DispatchTime uptime, in integer nanoseconds.
        # Sample the local clock first so translation cannot move a sample into the future.
        anchor = perf_counter_ns()
        self.clock = CaptureClock(self.api.skydivelight_clock(), anchor, 1_000_000_000)
        self.lock = Lock()
        self.closed = False
        self.handles = set()
        self.audio = None
        self.seq = 0
        self.id = uuid4().hex
        self.last = None

    def rect_for(self, ref):
        # All layout changes terminate the current grant.
        return self.target.rect if not self.closed and ref == self.last else None

    def _close(self, handles):
        with self.lock:
            for h in handles:
                if h in self.handles:
                    self.handles.remove(h)
                    self.api.skydivelight_close(h)
                    if h == self.audio:
                        self.audio = None

    def stop_audio(self):
        with self.lock:
            h = self.audio
        self._close([h])

    def stop(self):
        with self.lock:
            self.closed = True
            self.mapping.invalidate()
            handles = tuple(self.handles)
        self._close(handles)

    def _read(self, handle, buf):
        with self.lock:
            if handle not in self.handles:
                return 0, 0
            stamp = c.c_uint64()
            result = self.api.skydivelight_read_at(handle, buf, len(buf), c.byref(stamp))
            if result < 0:
                raise _FAILURES.get(result, OSError)("capture unavailable")
            return result, self.clock.at(stamp.value, now_ns=perf_counter_ns()) if result else 0

    async def frames(self, grant):
        if grant != self.grant or not grant.video:
            raise PermissionError("video not authorized")
        self.target.validate()
        _, _, w, h = self.target.rect
        tiles = []
        canvas = bytearray(4*w*h) if len(self.target.surfaces) > 1 else None
        start = perf_counter_ns()
        last_check = last_sent = 0
        try:
            for s, m in zip(self.target.surfaces, self.target.maps):
                x, y, r, b = m.source
                buf = c.create_string_buffer((r-x)*(b-y)*4)
                with self.lock:
                    if self.closed:
                        return
                    handle = self.api.skydivelight_video(s.identifier, s.pid, r-x, b-y, self.fps, self.cursor)
                    self.handles.add(handle)
                    tiles.append([handle, buf, m.source, 0])
            while not self.closed:
                now = perf_counter_ns()
                if now - last_check > 150_000_000:
                    self.target.validate()
                    last_check = now
                for tile in tiles:
                    handle, buf, (x, y, r, b), stamp = tile
                    fresh, captured = self._read(handle, buf)
                    if fresh:
                        tile[3] = captured
                        if canvas is not None:
                            src = memoryview(buf).cast("B")
                            stride = (r-x)*4
                            for i in range(b-y):
                                p = ((y+i)*w + x)*4
                                canvas[p:p+stride] = src[i*stride:(i+1)*stride]
                    elif now - (stamp or start) > (2 if stamp else 6)*10**9:
                        raise TimeoutError("no fresh capture")
                stamp = max(t[3] for t in tiles)
                if not self.closed and all(t[3] for t in tiles) and stamp > last_sent:
                    self.seq += 1
                    last_sent = stamp
                    self.last = FrameRef(grant.scope, self.seq, f"{self.id}-{self.seq}", stamp, w, h)
                    self.mapping.remember(self.last)
                    yield self.last, BgraFrame(bytes(canvas) if canvas is not None else buf.raw, self.target.rect)
                await asyncio.sleep(max(.002, 1/self.fps - (perf_counter_ns()-now)/1e9))
        finally:
            self._close([t[0] for t in tiles])

    async def samples(self, grant):
        if grant != self.grant or not grant.audio or not self.microphone:
            raise PermissionError("microphone not authorized")
        buf = c.create_string_buffer(BLOCK_BYTES)
        with self.lock:
            if self.closed or self.audio:
                raise PermissionError("closed or duplicate microphone")
            handle = self.audio = self.api.skydivelight_audio(self.microphone.encode())
            self.handles.add(handle)
        previous = 0
        last_stamp = None
        try:
            while self.audio == handle and not self.closed:
                seq, stamp = self._read(handle, buf)
                if seq:
                    if self.audio == handle and not self.closed:
                        flags = int(seq != previous + 1)
                        # Native slots are ordered, but capture time is estimated
                        # from callback arrival and buffered PCM. A delayed callback
                        # followed by a burst can invert adjacent timestamps.
                        if last_stamp is not None and stamp - last_stamp < _AUDIO_TICK_NS:
                            if last_stamp - stamp >= BLOCK_NS:
                                # Never relabel old audio as fresh. The next slot
                                # reports the actual capture gap to the recognizer.
                                continue
                            stamp = last_stamp + _AUDIO_TICK_NS
                            flags |= 4  # timestamp uncertain, no PCM lost
                        last_stamp = stamp
                        yield stamp, PcmBlock(buf.raw, seq, flags)
                    previous = seq
                else:
                    await asyncio.sleep(.004)
        finally:
            self._close([handle])
