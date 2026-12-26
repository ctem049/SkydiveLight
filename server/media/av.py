"""Decode low-latency H.264 access units and mono 20 ms Opus. No device access."""
import asyncio
from collections import deque
from dataclasses import replace

from inference.api import RGB
from shared.events import Grant, Video
from shared.protocol import ServerLink

from ..observation.display import Display


def _canvas(frame, width, height, x=0, y=0):
    """Position decoded RGB without leaking row alignment or encoder padding."""
    import av
    if (frame.width, frame.height, x, y) == (width, height, 0, 0):
        return frame
    result = av.VideoFrame(width, height, "rgb24")
    src, dst = frame.planes[0], result.planes[0]
    count = min(width - x, frame.width) * 3
    source, target = memoryview(src), memoryview(dst)
    target[:] = bytes(dst.buffer_size)
    for row in range(min(frame.height, height - y)):
        a = row * src.line_size
        b = (row + y) * dst.line_size + x * 3
        target[b:b + count] = source[a:a + count]
    return result


def project(frame, ref, display: Display, *, interpolation="BILINEAR", transport="source") -> RGB:
    """Match the source, letterbox and model-grid spaces used by Display.point."""
    w, h = ref.width, ref.height
    if (w, h) != display.bounds[2:]:
        raise ValueError("capture differs from negotiated desktop")
    grid = display.grid
    if transport == "canvas":
        if (frame.width, frame.height) != display.transport_size:
            raise ValueError("decoded geometry does not match negotiated canvas")
        # Letterboxing and grid padding already happened on the client.
        # A custom ratio has the final dimensions: only convert YUV to RGB.
        sized = frame.reformat(width=grid[0], height=grid[1], format="rgb24", interpolation=interpolation)
    elif transport == "source":
        if (frame.width, frame.height) != (w + w % 2, h + h % 2):
            raise ValueError("decoded geometry does not match source")
        if (frame.width, frame.height) != (w, h):
            frame = _canvas(frame.reformat(format="rgb24"), w, h)
        left, top, width, height = display.viewport
        sized = frame.reformat(width=width, height=height, format="rgb24", interpolation=interpolation)
        if display.scale == "fixed":
            sized = _canvas(sized, *display.transport_size, left, top)
            sized = sized.reformat(width=grid[0], height=grid[1], format="rgb24", interpolation=interpolation)
        else:
            sized = _canvas(sized, *grid)
    else:
        raise ValueError("unsupported video transport")
    plane = sized.planes[0]
    row_bytes = grid[0] * 3
    view = memoryview(plane)
    if row_bytes == plane.line_size:
        pixels = bytes(view[:row_bytes * grid[1]])
    else:
        pixels = b"".join(view[y * plane.line_size:y * plane.line_size + row_bytes]
                          for y in range(grid[1]))
    return RGB(ref.seq, *grid, pixels)


class VideoDecoder:
    def __init__(self, grant: Grant, display: Display, *, interpolation="BILINEAR", transport="source"):
        if transport not in ("source", "canvas"):
            raise ValueError("unsupported video transport")
        self.transport = transport
        if interpolation not in ("BILINEAR", "BICUBIC", "LANCZOS"):
            raise ValueError("unsupported display interpolation")
        self.interpolation = interpolation
        self.grant, self.display = grant, display
        self._codec = None
        self._last = -1
        self._lock = asyncio.Lock()

    def _decode(self, packet):
        import av
        ref = packet.frame
        if ref.seq <= self._last or self.display.bounds[2:] != (ref.width, ref.height):
            raise ValueError("stale video or changed target")
        self._last = ref.seq
        if self._codec is None:
            self._codec = av.CodecContext.create("h264", "r")
            self._codec.thread_count = 1
        data = av.Packet(packet.data)
        data.pts = data.dts = ref.seq
        try:
            frames = self._codec.decode(data)
            if (len(frames) != 1 or frames[0].pts != ref.seq or frames[0].is_corrupt):
                raise ValueError("expected one current, intact frame per packet")
            rgb = project(frames[0], ref, self.display, interpolation=self.interpolation,
                          transport=self.transport)
            return rgb
        except Exception:
            self._codec = None
            raise

    async def __call__(self, packet: Video) -> RGB:
        if not self.grant.video or packet.frame.scope != self.grant.scope:
            raise PermissionError("unauthorized video")
        async with self._lock:
            return await asyncio.to_thread(self._decode, packet)


class _Opus:
    def __init__(self):
        import av
        self.decoder = av.CodecContext.create("libopus", "r")
        self.decoder.layout = "mono"
        self.decoder.format = "s16"
        self.converter = av.AudioResampler(format="s16", layout="mono", rate=16000, frame_size=320)
        self.pending = deque()

    def _resample(self, frame):
        output = []
        for block in self.converter.resample(frame):
            if not self.pending or not 0 < block.samples <= 320:
                raise ValueError("audio clock mismatch")
            pcm = bytes(memoryview(block.planes[0])[:block.samples * 2])
            output.append(replace(self.pending.popleft(), data=pcm.ljust(640, b"\0")))
        return output

    def push(self, packet):
        import av
        if packet.duration_ns != 20_000_000 or not packet.data:
            raise ValueError("expected one 20 ms Opus packet")
        frames = self.decoder.decode(av.Packet(packet.data))
        if len(frames) != 1 or frames[0].samples != 960 or frames[0].sample_rate != 48000:
            raise ValueError("unexpected Opus clock")
        self.pending.append(packet)
        result = self._resample(frames[0])
        if len(self.pending) > 1:
            raise ValueError("resampler did not advance")
        return result

    def finish(self):
        return self._resample(None) if self.pending else []


class Receiver:
    """Per-grant ServerLink adapter. The decoder never substitutes a different frame."""

    def __init__(self, grant: Grant, link: ServerLink, display: Display, *,
                 interpolation="BILINEAR", transport="source"):
        self.grant = grant
        self._link = link
        self.decode = VideoDecoder(grant, display, interpolation=interpolation, transport=transport)
        self.audio_errors = 0

    def video(self):
        return self._link.video()

    def events(self):
        return self._link.events()

    async def dispatch(self, command):
        await self._link.dispatch(command)

    async def close(self):
        await self._link.close()

    async def audio(self):
        if not self.grant.audio:
            return
        last = -1
        codec = None
        epoch = -1
        async for packet in self._timed_audio():
            if packet is None:
                if codec is not None:
                    for chunk in codec.finish():
                        yield chunk
                    codec = None
                continue
            if packet.scope != self.grant.scope or packet.seq <= last:
                continue
            if packet.epoch < epoch:
                continue
            if packet.epoch != epoch:
                # Preserve the previous epoch on every tail sample. Only the
                # speech period owner knows whether this was a mute or a cancel.
                if codec is not None:
                    for chunk in codec.finish():
                        yield chunk
                epoch, codec = packet.epoch, None
            if codec is not None and packet.seq != last + 1:
                # Flush the buffered tail on its original timestamp. The speech
                # layer then fills short gaps once, or marks a damaged utterance.
                for chunk in codec.finish():
                    yield chunk
                codec = None
            last = packet.seq
            if codec is None:
                codec = _Opus()
            try:
                decoded = codec.push(packet)
            except ValueError:
                self.audio_errors += 1
                for chunk in codec.finish():
                    yield chunk
                codec = None
                continue
            for chunk in decoded:
                yield chunk
        if codec is not None:
            for chunk in codec.finish():
                yield chunk

    async def _timed_audio(self):
        """Drain the one resampler tail on a quiet track without cancelling the read."""
        source = aiter(self._link.audio())
        pending = None
        try:
            while True:
                pending = asyncio.ensure_future(anext(source))
                if not (await asyncio.wait((pending,), timeout=.10))[0]:
                    yield None
                try:
                    packet = await pending
                except StopAsyncIteration:
                    return
                yield packet
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if hasattr(source, "aclose"):
                await source.aclose()
