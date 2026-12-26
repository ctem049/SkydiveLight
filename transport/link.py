"""Per-grant adapters from RTC callbacks to shared.protocol streams."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

from shared.events import (
    Action, ActionProgress, AnnotationState, Audio, AudioBoundary, Grant, MediaStatus, Overlay, Receipt, SpeechAck, Video, VideoGap,
)
from shared.protocol import Command, Report
from shared.protocol.failures import MediaBackpressure
from shared.wire import decode, encode

from ._native import Native, _TRACKS
from .media import Join, Sender, metadata
from .rtp import read_rtp
from . import records
from .timing import Echo


class _Inbox:
    """Control stream and SCTP display. A queued render cannot delay pending control."""

    def __init__(self):
        self.control = deque()
        self.display = deque()
        self.ready = asyncio.Event()
        self.done = False

    def push(self, item):
        lane = self.display if isinstance(item, Overlay) else self.control
        if len(lane) >= 512:
            raise BufferError("reliable RTC consumer stalled")
        lane.append(item)
        self.ready.set()

    async def read(self):
        while not self.done:
            if self.control or self.display:
                yield (self.control or self.display).popleft()
            else:
                self.ready.clear()
                await self.ready.wait()

    def end(self):
        self.done = True
        self.control.clear()
        self.display.clear()
        self.ready.set()


class Peer:
    def __init__(self, offer, config, *, client):
        self.offer = offer
        self.grant = offer.grant
        self.client = client
        self.loop = asyncio.get_running_loop()
        self.tracks = {k for k in _TRACKS if getattr(self.grant, k)}
        self.gathered = asyncio.Event()
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()
        self.error = None
        self.on_close = None
        self._shutdown = None
        self._guard = Lock()
        self._inflight = self._bytes = 0
        self._overflow = False
        self._messages = _Inbox()
        self._senders = {k: Sender(k) for k in self.tracks}
        self._joins = {k: Join(k, config.media_ttl) for k in self.tracks}
        self._media = {"audio": asyncio.Queue(24), "video": asyncio.Queue(6)}
        self._ssrc = None
        self._expiry = None
        self._ttl = config.media_ttl
        self._lanes = {}
        self._control = self._reader = None
        self.echo = Echo(client)
        self._writes = asyncio.Lock()
        self._timeout = config.timeout
        self._native = Native(config, self._notify)
        self._lanes = {v: k for k, v in self._native.channels.items()}

    def _notify(self, *event):
        """Bound cross-thread callbacks too, including a blocked Python loop."""
        size = len(event[-1]) if isinstance(event[-1], bytes) else 0
        with self._guard:
            if self._overflow or self.closed.is_set() or self.loop.is_closed():
                return
            if self._inflight >= 8192 or self._bytes + size > 32 * 1024 * 1024:
                if (event[0] in ("frame", "rtp") or
                        event[0] == "message" and self._lanes.get(event[1]) == "metadata"):
                    return
                self._overflow = True
                self.loop.call_soon_threadsafe(self._end, BufferError("RTC callback overflow"))
                return
            self._inflight += 1
            self._bytes += size
            self.loop.call_soon_threadsafe(self._handle, event, size)

    def _handle(self, event, size):
        with self._guard:
            self._inflight -= 1
            self._bytes -= size
        if self.closed.is_set():
            return
        kind, *args = event
        try:
            if kind == "gathered":
                self.gathered.set()
            elif kind == "track":
                self._native.receiver(args[0], set() if self.client else self.tracks)
            elif kind == "message":
                self._receive(self._lanes[args[0]], args[1])
            elif kind == "frame":
                self._frame(*args)
            elif kind == "rtp":
                track, data = args
                if self.client or self._native.tracks.get("video") != track:
                    raise PermissionError("unexpected video RTP track")
                part = read_rtp(data, _TRACKS["video"][1])
                if self._ssrc is not None and self._ssrc != part.ssrc:
                    raise ValueError("video SSRC changed during grant")
                self._ssrc = part.ssrc
                self._match("video", part.timestamp, fragment=part)
            elif kind == "closed":
                self._end(ConnectionError("RTC disconnected"))
            elif kind != "open":
                raise ValueError("unexpected RTC callback")
            self.changed.set()
        except Exception as exc:
            self._end(exc)

    def _check(self):
        if self.closed.is_set():
            raise ConnectionError("RTC link closed") from self.error

    async def local_description(self):
        self._check()
        if self.client:
            for kind in ("video", "audio"):
                if kind in self.tracks:
                    self._native.sender(kind)
        self._native.set_local("offer" if self.client else "answer")
        await self.gathered.wait()
        self._check()
        return self._native.description()

    def remote_description(self, sdp):
        self._check()
        self._native.set_remote("answer" if self.client else "offer", sdp)

    async def wait_open(self):
        while True:
            self._check()
            if self.tracks == self._native.tracks.keys() and self._native.open():
                self._expiry = self.loop.call_later(self._ttl, self._expire)
                return
            self.changed.clear()
            await self.changed.wait()

    def _expire(self):
        for join in self._joins.values():
            join.expire(self.loop.time())
        self._expiry = self.loop.call_later(self._ttl, self._expire)

    def selected_pair(self):
        """Local diagnostics only. Never include SDP, ICE secrets or endpoint IDs."""
        self._check()
        return self._native.selected_pair()

    @property
    def dropped(self):
        return {kind: join.dropped for kind, join in self._joins.items()}

    @property
    def loss_reasons(self):
        return {kind: dict(join.losses) for kind, join in self._joins.items()}

    @property
    def repaired_reordering(self):
        return self._joins["video"].repaired if "video" in self._joins else 0

    def _validate(self, item, *, command):
        if not isinstance(item, Command if command else Report):
            raise ValueError("wrong RTC message direction")
        scope = item.basis.frame.scope if isinstance(item, Action) else item.scope
        grant = self.grant
        if (scope != grant.scope or (isinstance(item, Grant) and item != grant)
                or (isinstance(item, (Action, ActionProgress, Receipt)) and not grant.input)
                or (isinstance(item, AnnotationState) and not grant.overlay)
                or (isinstance(item, Overlay) and (
                    not grant.overlay or item.basis.frame.scope != grant.scope))
                or (isinstance(item, SpeechAck) and not self.offer.voice_receipts)
                or (isinstance(item, MediaStatus) and not getattr(grant, "audio" if item.source == "asr" else "video"))
                or (isinstance(item, AudioBoundary) and not grant.audio)
                or (isinstance(item, VideoGap) and not grant.video)):
            raise PermissionError("message exceeds RTC authorization")

    def _receive(self, lane, data):
        if lane in ("control", "metadata") and data.startswith(Echo.prefix):
            reply = self.echo.receive(lane, data)
            if reply:
                self._probe(lane, reply)
            return
        if lane == "metadata":
            if self.client:
                raise PermissionError("inbound media not authorized")
            descriptor = metadata(data)
            packet, _, tick, _ = descriptor
            kind = self._check_media(packet)
            self._match(kind, tick & 0xffffffff, descriptor=descriptor)
            return
        item = decode(data)
        if isinstance(item, Overlay) != (lane == "display"):
            raise ValueError("incorrect RTC delivery lane")
        self._validate(item, command=self.client)
        self._messages.push(item)
        return item

    def _probe(self, lane, data):
        if lane == "metadata":
            try:
                self._native.send(lane, data)
            except MediaBackpressure:
                pass
        elif self._control and not self._writes.locked():
            # A tiny timing sample may be skipped, never queued ahead of input.
            self._control.write(records.frame(data))

    def _check_media(self, packet):
        if isinstance(packet, Video):
            kind, scope = "video", packet.frame.scope
            ref = packet.frame
            if not ref.capture_id or min(ref.width, ref.height) <= 0 or ref.seq < 0:
                raise ValueError("invalid source frame")
        elif isinstance(packet, Audio):
            kind, scope = "audio", packet.scope
            if packet.duration_ns != 20_000_000 or packet.epoch < 0 or packet.seq < 0:
                raise ValueError("invalid Opus identity")
        else:
            raise TypeError("invalid RTC sample")
        if kind not in self.tracks or scope != self.grant.scope:
            raise PermissionError("media exceeds RTC authorization")
        return kind

    def _frame(self, track, payload, timestamp, data):
        for kind, identifier in self._native.tracks.items():
            if identifier == track and _TRACKS[kind][1] == payload and not self.client:
                self._match(kind, timestamp, data=data)
                return
        raise ValueError("incorrect RTP track or codec")

    def _match(self, kind, timestamp, **part):
        join = self._joins[kind]
        packet = join.feed(timestamp, self.loop.time(), **part)
        if packet is None:
            return
        queue = self._media[kind]
        if queue.full():
            if kind == "video":
                # A missing reference invalidates all dependent P frames.
                join.losses["slow_consumer"] += queue.qsize()
                while not queue.empty():
                    queue.get_nowait()
                if not join.independent:
                    join.needs_idr = True
                    join.losses["slow_consumer"] += 1
                    return
            else:
                queue.get_nowait()
                join.losses["slow_consumer"] += 1
        queue.put_nowait(packet)

    async def _read(self, kind):
        if kind not in self.tracks:
            return
        while not self.closed.is_set():
            packet = await self._media[kind].get()
            if packet is None or self.closed.is_set():
                return
            yield packet

    def bind_control(self, reader, writer):
        self._check()
        if self._control is not None:
            raise RuntimeError("control already attached")
        self._control = writer
        self._reader = asyncio.create_task(self._control_loop(reader))

    async def _control_loop(self, reader):
        try:
            while not self.closed.is_set():
                data = await records.read(reader, limit=records.CONTROL_LIMIT)
                self._receive("control", data)
        except Exception as exc:
            self._end(exc)

    async def _send(self, item):
        self._check()
        self._validate(item, command=not self.client)
        data = encode(item)
        if isinstance(item, Overlay):
            self._native.send("display", data)
            return
        try:
            async with asyncio.timeout(self._timeout), self._writes:
                self._check()
                await records.send(self._control, data, limit=records.CONTROL_LIMIT)
        except Exception as exc:
            self._end(exc)
            raise

    def _end(self, error=None):
        if self.closed.is_set():
            return
        self.error = error
        self.closed.set()
        self.changed.set()
        self.gathered.set()
        if self._expiry:
            self._expiry.cancel()
        self._messages.end()
        for queue in self._media.values():
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(None)
        for join in self._joins.values():
            join.pending.clear()
            join.bytes = 0
        cleanup = [asyncio.to_thread(self._native.close)]
        if self._control is not None:
            self._control.close()
            if self._reader is not asyncio.current_task():
                self._reader.cancel()
            cleanup.append(records.finish(self._control))
        self._shutdown = asyncio.gather(*cleanup)
        if self.on_close:
            self.on_close(self)

    async def close(self):
        self._end()
        await asyncio.shield(self._shutdown)


@dataclass(frozen=True, slots=True)
class VideoFeedback:
    sent: int
    ready: int | None
    gaps: int
    queued_bytes: int
    ready_roundtrip_ns: int | None
    control_rtt_ns: int | None = None
    media_rtt_ns: int | None = None
    awaiting_ready_ns: int | None = None


class Client(Peer):
    def __init__(self, offer, config, *, client):
        super().__init__(offer, config, client=client)
        self._sent_video = OrderedDict()
        self._decoded = self._ready_roundtrip_ns = None
        self._gaps, self._gap_seq = 0, -1
        self._expect_ready = config.media_reports
        self._ready_since = None

    def _receive(self, lane, data):
        item = super()._receive(lane, data)
        if isinstance(item, VideoGap) and item.through_seq > self._gap_seq:
            self._gap_seq = item.through_seq
            self._gaps += 1
        elif (isinstance(item, MediaStatus) and item.source == "video" and item.status == "ready"
              and (self._decoded is None or item.seq > self._decoded)):
            # seq counts successful decodes. Only a source frame_seq can
            # establish send-to-decode-report time on this client's clock.
            self._decoded = item.seq
            stamp = self._sent_video.pop(item.frame_seq, None)
            now = perf_counter_ns()
            if item.frame_seq is not None:
                while self._sent_video and next(iter(self._sent_video)) <= item.frame_seq:
                    self._sent_video.popitem(last=False)
            self._ready_since = now if self._sent_video else None
            self._ready_roundtrip_ns = None if stamp is None else now - stamp

    def video_feedback(self) -> VideoFeedback:
        self._check()
        age = (perf_counter_ns() - self._ready_since
               if self._expect_ready and self._ready_since is not None else None)
        return VideoFeedback(self._senders["video"].serial, self._decoded, self._gaps,
                             self._native.media_backlog(), self._ready_roundtrip_ns,
                             self.echo.rtt("control"), self.echo.rtt("metadata"), age)

    async def send_video(self, frame: Video):
        if not isinstance(frame, Video):
            raise TypeError("expected Video")
        stamp = perf_counter_ns()
        self._sample(frame)
        if self._ready_since is None:
            self._ready_since = stamp
        if self._expect_ready and (probe := self.echo.sample(stamp)):
            self._probe("control", probe)
            self._probe("metadata", probe)
        self._sent_video[frame.frame.seq] = stamp
        if len(self._sent_video) > 128:
            self._sent_video.popitem(last=False)

    async def send_audio(self, chunk: Audio):
        if not isinstance(chunk, Audio):
            raise TypeError("expected Audio")
        self._sample(chunk)

    def _sample(self, packet):
        self._check()
        kind = self._check_media(packet)
        timestamp, descriptor = self._senders[kind].describe(packet)
        self._native.send("metadata", descriptor)
        self._native.send_media(kind, timestamp, packet.data)

    async def report(self, event: Report):
        await self._send(event)

    def commands(self):
        return self._messages.read()


class Server(Peer):
    def video(self):
        return self._read("video")

    def audio(self):
        return self._read("audio")

    def events(self):
        return self._messages.read()

    async def dispatch(self, command: Command):
        await self._send(command)
