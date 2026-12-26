"""Latest-only X11 screen producer and an optional owner-supplied virtual PCM stream."""
import asyncio
from collections import deque
import socket
from struct import Struct
from threading import Event, Lock, Thread
from time import perf_counter_ns
from uuid import uuid4

from shared.events import FrameRef
from ...media.av import BgraFrame, PcmBlock


# One local datagram per 20 ms. Same-host monotonic clock and increasing source slot.
PCM_HEADER = Struct("!QQ")
PCM_SIZE = 1920


class VirtualAudio:
    def __init__(self, channel):
        if channel.family != socket.AF_UNIX or channel.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_DGRAM:
            raise ValueError("virtual audio requires a dedicated local datagram socket")
        self.channel = channel
        self.channel.setblocking(False)
        self._period = 0
        self._last = self._stamp = 0

    def mute(self):
        self._period += 1

    async def samples(self, stopped):
        loop = asyncio.get_running_loop()
        epoch, floor = self._period, perf_counter_ns()
        while not stopped.is_set() and epoch == self._period:
            data = await loop.sock_recv(self.channel, PCM_HEADER.size + PCM_SIZE + 1)
            if stopped.is_set() or epoch != self._period:
                return
            if len(data) != PCM_HEADER.size + PCM_SIZE:
                raise ValueError("invalid virtual audio block size")
            slot, ns = PCM_HEADER.unpack_from(data)
            if ns < floor:  # never replay queued speech after mute or a retry
                continue
            if slot <= self._last or not self._stamp < ns <= perf_counter_ns():
                raise ValueError("invalid virtual audio timeline")
            self._last, self._stamp = slot, ns
            yield ns, PcmBlock(data[PCM_HEADER.size:], slot)


class Capture:
    """One producer per grant. A slow consumer cannot accumulate pending frames."""

    def __init__(self, grant, owner, reader, fps, audio=None):
        self.grant, self.owner, self.reader = grant, owner, reader
        self.period = 1_000_000_000 // fps
        self.audio = audio
        self._prefix = uuid4().hex
        self._closing, self._lock = Event(), Lock()
        self._ready = asyncio.Event()
        self._thread = self._loop = self._pending = None
        self._sent = deque(maxlen=2)
        self.dropped = 0

    def _wake(self):
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._ready.set)

    def _produce(self):
        seq = 0
        try:
            while not self._closing.is_set():
                stamp = perf_counter_ns()
                raw = self.reader.read()
                if self._closing.is_set() or self.owner.stopped.is_set():
                    break
                seq += 1
                target = self.owner.target
                frame = FrameRef(self.grant.scope, seq, f"{self._prefix}-{seq}", stamp,
                                 target.width, target.height)
                with self._lock:
                    pending = self._pending is not None
                    self._pending = frame, BgraFrame(raw, target.rect)
                if pending:
                    self.dropped += 1
                else:
                    self._wake()
                self._closing.wait(max(0, stamp + self.period - perf_counter_ns()) / 1e9)
        except Exception as exc:
            if not self._closing.is_set() and not self.owner.stopped.is_set():
                self.owner.revoke(exc)
        finally:
            self.stop()

    async def frames(self, grant):
        if self.grant != grant or not grant.video:
            raise PermissionError("video outside grant")
        if self._thread is None and not self._closing.is_set():
            self._loop = asyncio.get_running_loop()
            thread = Thread(target=self._produce, name="x11-capture", daemon=True)
            thread.start()
            self._thread = thread
        while not self._closing.is_set():
            await self._ready.wait()
            self._ready.clear()
            with self._lock:
                item, self._pending = self._pending, None
            if item is not None and not self._closing.is_set() and not self.owner.stopped.is_set():
                self._sent.append(item[0])
                yield item

    def rect_for(self, frame):
        return self.owner.target.rect if frame in self._sent else None

    def samples(self, grant):
        if self.grant != grant or not grant.audio or self.audio is None:
            raise PermissionError("audio outside grant")
        return self.audio.samples(self._closing)

    def stop_audio(self):
        if self.audio is not None:
            self.audio.mute()

    def stop(self):
        self._closing.set()
        self.stop_audio()
        self._wake()

    def join(self, timeout):
        if self._thread is not None:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True
