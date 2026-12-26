"""One Windows capture instance per authorization. Stop never waits for a network."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from threading import Lock
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from client import Rect
from client.capture import BLOCK_BYTES, DEFAULT_FPS, BgraFrame, PcmBlock
from client.platform import UnexpectedVideoEnd
from shared.events import FrameRef, Grant

from .channel import Channel, StopSignal
from .device import Microphone, NativeDevice, microphones
from .geometry import (FullDesktop, Monitor, Target, Window, current_rect, monitor_rects, monitors,
                       validate_capture_bounds)

__all__ = [
    "BgraFrame", "Device", "FullDesktop", "Microphone", "Monitor", "Rect", "Target", "Window",
    "WindowsCapture", "current_rect", "microphones", "monitor_rects", "monitors", "validate_capture_bounds",
]


class Device(Protocol):
    """Blocking sources, each on its own thread. Times are perf_counter_ns()."""

    def video(self, target: Target, fps: int, stop: StopSignal,
              emit: Callable[[int, int, BgraFrame], None]) -> None: ...

    def audio(self, stop: StopSignal, emit: Callable[[int, int, bytes], None]) -> None: ...


class WindowsCapture:
    def __init__(self, target: Target | None = None, *, fps=DEFAULT_FPS, dll=None, endpoint_id: str | None = None,
                 device: Device | None = None, video_queue=1, audio_queue=10,
                 geometry_limit=1024, overlay_hwnd: int | None = None):
        if target is not None and not isinstance(target, (Window, Monitor, FullDesktop)):
            raise TypeError("expected an explicit Window, Monitor or FullDesktop")
        if type(fps) is not int or not 1 <= fps <= 240:
            raise ValueError("fps must be in [1, 240]")
        if any(type(x) is not int or x < 1 for x in (video_queue, audio_queue, geometry_limit)):
            raise ValueError("queue and geometry limits must be positive integers")
        self._target, self._fps = target, fps
        if device is not None and endpoint_id is not None:
            raise ValueError("configure an injected device's endpoint directly")
        self._device = device if device is not None else NativeDevice(target, dll, endpoint_id, overlay_hwnd)
        self._capacity = {"video": video_queue, "audio": audio_queue}
        self._limit = geometry_limit
        self._rects = OrderedDict()
        self._id = uuid4().hex
        self._seq = {"video": 0, "audio": 0}
        self._last_ns = {"video": -1, "audio": -1}
        self._drops = {"video": 0, "audio": 0}
        self._lock = Lock()
        self._closed = False
        self._scope = None
        self._channels: dict[str, Channel] = {}

    @property
    def target(self):
        return self._target

    def minimized(self):
        query = getattr(self._device, "minimized", None)
        return isinstance(self._target, Window) and query is not None and query(self._target)

    @property
    def endpoint_id(self) -> str | None:
        return getattr(self._device, "endpoint_id", None)

    @property
    def dropped(self):
        """Drops due to application backpressure only, by raw stream."""
        with self._lock:
            return {k: n + (self._channels[k].dropped if k in self._channels else 0)
                    for k, n in self._drops.items()}

    def rect_for(self, ref: FrameRef) -> Rect | None:
        """Exact identity only. The executor must pin its own active mappings."""
        with self._lock:
            return self._rects.get(ref)

    def _open(self, name: str, grant: Grant) -> Channel:
        if getattr(grant, name) is not True:
            raise PermissionError(f"{name} not authorized")
        if name == "video" and self._target is None:
            raise PermissionError("missing video target")

        def source(stop, push):
            if previous:
                previous.worker.join(2)
                if previous.worker.is_alive():
                    raise TimeoutError("prior capture worker did not stop")
            if stop.is_set():
                return
            base = self._seq[name]
            # A bounded mailbox may evict the fault-bearing slot. Cumulative
            # counters retain each distinct fault until a block is consumed.
            faults = [0, 0, 0]

            def emit(slot, ns, data):
                seq = base + slot
                if seq <= self._seq[name] or ns <= self._last_ns[name]:
                    raise ValueError(f"nonmonotonic {name} source")
                self._seq[name], self._last_ns[name] = seq, ns
                if name == "video":
                    left, top, right, bottom = data.rect
                    ref = FrameRef(grant.scope, seq, f"{self._id}-{seq}", ns,
                                   right - left, bottom - top)
                    push((ref, data))
                else:
                    if len(data) != BLOCK_BYTES:
                        raise ValueError("expected 960 mono PCM16 samples")
                    mask = getattr(data, "discontinuity", 0)
                    for i in range(3):
                        faults[i] += (mask >> i) & 1
                    push((ns, PcmBlock(data, seq), tuple(faults)))

            if name == "video":
                self._device.video(self._target, self._fps, stop, emit)
            else:
                self._device.audio(stop, emit)

        with self._lock:
            if self._closed or (self._scope is not None and grant.scope != self._scope):
                raise PermissionError("authorization ended or changed")
            self._scope = grant.scope
            previous = self._channels.get(name)
            if previous:
                if not previous.signal.is_set():
                    raise RuntimeError(f"{name} stream already open")
                self._drops[name] += previous.dropped
            channel = Channel(name, self._capacity[name], source)
            self._channels[name] = channel
            channel.worker.start()
            return channel

    async def frames(self, grant: Grant) -> AsyncIterator[tuple[FrameRef, BgraFrame]]:
        channel = self._open("video", grant)
        try:
            while (item := await channel.read()) is not None:
                ref, raw = item
                with self._lock:
                    if self._closed or channel.signal.is_set():
                        return
                    self._rects[ref] = raw.rect
                    if len(self._rects) > self._limit:
                        self._rects.popitem(last=False)
                yield ref, raw
            # Only this live source promises to run until cancellation. Drain
            # the worker's last frame before reporting an unrequested return.
            with self._lock:
                if not self._closed and not channel.signal.is_set():
                    raise UnexpectedVideoEnd()
        finally:
            channel.stop()

    async def samples(self, grant: Grant) -> AsyncIterator[tuple[int, bytes]]:
        channel = self._open("audio", grant)
        previous = (0, 0, 0)
        try:
            while (item := await channel.read()) is not None:
                ns, block, counters = item
                block.discontinuity = sum(1 << i for i in range(3) if counters[i] != previous[i])
                previous = counters
                yield ns, block
        finally:
            channel.stop()

    def stop_audio(self) -> None:
        """End this microphone stream only. An authorized caller may open another."""
        with self._lock:
            if channel := self._channels.get("audio"):
                channel.stop()

    def stop(self) -> None:
        """Irrevocable for this instance. Signal native cancellation even off-loop."""
        with self._lock:
            self._closed = True
            self._rects.clear()
            for channel in self._channels.values():
                channel.stop()

    def join(self, timeout: float = 2.0) -> bool:
        """Optional shutdown barrier. Run off-loop after stop()."""
        end = perf_counter() + timeout
        with self._lock:
            channels = tuple(self._channels.values())
        for channel in channels:
            channel.worker.join(max(0, end - perf_counter()))
        return all(not c.worker.is_alive() for c in channels)
