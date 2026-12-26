"""Bounded, one-input/one-packet encoders. Importing this module needs no codecs."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter_ns

from shared.events import Audio, FrameRef, Scope, Video
from shared.protocol.geometry import Geometry

from ..capture import (BLOCK_BYTES, BLOCK_MS, BLOCK_NS, BLOCK_SAMPLES, DEFAULT_FPS, PCM_RATE,
                       BgraFrame, PcmBlock)
from ..diagnostics import error_tag
from . import TransientEncodeError
from .rate import Adaptation, Rate, VideoStatus
from .streams import managed_stream


def _av():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("install the optional PyAV codec package (tested with av==16.1.0)") from exc
    return av


def _bgra(av, width, height, data, *, pad_even, reuse=None):
    # 4:2:0 needs even dimensions. Replicate the edge; never stretch the source
    # or expose the uninitialized bytes in FFmpeg's aligned planes.
    w, h = (width + width % 2, height + height % 2) if pad_even else (width, height)
    if reuse is not None and (reuse.width, reuse.height) == (w, h):
        # This scratch frame never leaves the encoder. A filter may still own
        # references to the plane, so let FFmpeg detach them before writing.
        frame = reuse
        frame.make_writable()
    else:
        frame = av.VideoFrame(w, h, "bgra")
    plane = frame.planes[0]
    stride = width * 4
    if stride == plane.line_size and frame.height == height:
        plane.update(data)
    else:
        src, dst = memoryview(data), memoryview(plane)
        for y in range(frame.height):
            i, j = min(y, height - 1) * stride, y * plane.line_size
            dst[j:j + stride] = src[i:i + stride]
            if frame.width > width:
                dst[j + stride:j + stride + 4] = src[i + stride - 4:i + stride]
    return frame


class _Canvas:
    """One scaler per grant. Never submit two frames to the graph at once."""

    def __init__(self, av, display, parallel):
        self.av = av
        self.display = display
        self.parallel = parallel
        self.graph = None
        self.kernel = "BILINEAR" if display.scale == "fixed" else "LANCZOS"

    def _open(self, frame, w, h):
        graph = self.av.filter.Graph()
        source = graph.add_buffer(width=frame.width, height=frame.height, format="bgra",
                                  time_base=Fraction(1, 1))
        scale = graph.add("scale", args=f"w={w}:h={h}:flags={self.kernel.lower()}:threads=4")
        graph.link_nodes(source, scale, graph.add("buffersink"))
        graph.configure()
        return graph

    def _resize(self, frame, seq, w, h):
        if self.parallel:
            try:
                if self.graph is None:
                    self.graph = self._open(frame, w, h)
                frame.pts = seq
                self.graph.push(frame)
                result = self.graph.pull()
                if ((result.width, result.height, result.format.name) != (w, h, "bgra")
                        or result.pts != seq or result.is_corrupt):
                    raise RuntimeError("scale filter changed frame identity")
                return result
            except (self.av.error.FFmpegError, AttributeError, TypeError, ValueError, RuntimeError,
                    OSError, MemoryError) as error:
                # Abandon delayed outputs. No authorization, geometry or
                # source-order validation runs inside this retry boundary.
                self.graph = None
                self.parallel = False
        return frame.reformat(width=w, height=h, format="bgra", interpolation=self.kernel)

    def render(self, frame, seq):
        x, y, w, h = self.display.viewport
        dst_w, dst_h = self.display.transport_size
        if (w, h) != (frame.width, frame.height):
            frame = self._resize(frame, seq, w, h)
        if (w, h) == (dst_w, dst_h):
            return frame
        # Pad in packed pixels. Rounding a 4:2:0 chroma offset would shift
        # odd-sized viewports relative to the agreed input transform.
        canvas = self.av.VideoFrame(dst_w, dst_h, "bgra")
        src, dst = frame.planes[0], canvas.planes[0]
        source, target = memoryview(src), memoryview(dst)
        target[:] = bytes(dst.buffer_size)
        for row in range(h):
            a, b = row * src.line_size, (y + row) * dst.line_size + x * 4
            target[b:b + w * 4] = source[a:a + w * 4]
        return canvas


def _validate_source(ref, raw, display):
    left, top, right, bottom = raw.rect
    if (right - left, bottom - top) != (ref.width, ref.height):
        raise ValueError("source geometry differs from frame reference")
    if display is not None and (left, top, ref.width, ref.height) != display.bounds:
        raise ValueError("capture differs from negotiated desktop")


class _H264:
    def __init__(self, options):
        self.av = _av()
        self.options = options
        self.canvas = _Canvas(self.av, options.display, options.parallel_scale) if options.display else None
        self.context = self.shape = None
        self._since_idr = 0
        self.codec = options.video_codec
        if self.codec == "auto":
            self.codec = "libx264" if sys.platform == "darwin" else "h264_nvenc"
        self.fallback = ""
        self._previous_source = self._change_seq = None
        self._packed = None

    def _open(self, width, height, rate):
        c = self.av.CodecContext.create(self.codec, "w")
        c.width, c.height = width, height
        c.pix_fmt = "yuv420p"
        c.time_base = Fraction(1, rate.fps)
        c.framerate = Fraction(rate.fps, 1)
        c.bit_rate = rate.bitrate
        c.gop_size = rate.fps
        c.max_b_frames = 0
        if self.codec == "libx264":
            c.options = {
                "preset": "ultrafast", "tune": "zerolatency",
                "x264-params": "annexb=1:repeat-headers=1:scenecut=0:rc-lookahead=0",
            }
        else:
            c.options = {
                "preset": self.options.nvenc_preset, "tune": "ull", "zerolatency": "1",
                "delay": "0", "rc-lookahead": "0", "forced-idr": "1",
            }
        c.open()
        return c

    def prepare(self, width, height):
        """Open only. The first actual frame must start a fresh reference chain."""
        rate = Rate(self.options.fps, self.options.target_bitrate(width, height))
        size = self.options.encoded_size(width, height)
        try:
            self.context = self._open(*size, rate)
        except (self.av.error.FFmpegError, RuntimeError, ValueError, OSError) as error:
            self._fallback(error)
            self.context = self._open(*size, rate)
        self.shape = width, height, rate

    def _fallback(self, error):
        if self.options.video_codec != "auto" or self.codec != "h264_nvenc":
            raise error
        self.fallback = f"h264_nvenc:{error_tag(error)}"
        self.context = self.shape = None
        self.codec = "libx264"

    def _packet(self, image, ref, rate):
        shape = ref.width, ref.height, rate
        restart = self.shape != shape
        accelerator = self.codec == "h264_nvenc"
        if restart:
            if accelerator and self.shape and shape[:2] == self.shape[:2]:
                # Keep the hardware session alive. NVENC distributes bits at
                # its opening frame rate. Scale the per-packet budget for the
                # lower input cadence, whose actual clock remains in FrameRef.
                clock = self.context.framerate.numerator
                self.context.bit_rate = rate.bitrate * clock // rate.fps
            else:
                self.context = None
                self.context = self._open(image.width, image.height, rate)
            self.shape = shape
        independent = self._since_idr == 0 or restart or (accelerator and self._since_idr >= rate.fps)
        if independent:
            image.pict_type = self.av.video.frame.PictureType.I
        # Filter clocks are local. Preserve the source identity when the
        # encoder's time base changes during an adaptive restart.
        if image.time_base is not None:
            image.time_base = self.context.time_base
        image.pts = ref.seq
        try:
            packets = self.context.encode(image)
        except BlockingIOError as exc:
            raise TransientEncodeError("H.264 encoder not ready") from exc
        if len(packets) != 1 or packets[0].pts != ref.seq:
            raise TransientEncodeError("H.264 encoder delayed or reordered the source frame")
        data = bytes(packets[0])
        if not data.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
            raise RuntimeError("H.264 encoder did not return Annex B")
        if independent:
            kinds = {unit[0] & 31 for unit in data.split(b"\x00\x00\x01")[1:] if unit}
            if not {5, 7, 8} <= kinds:
                raise TransientEncodeError("H.264 restart lacks SPS/PPS/IDR")
        self._since_idr = 1 if independent else self._since_idr + 1
        return Video(ref, data, self._change_seq)

    def _pack(self, ref, raw):
        # Same pixels AND physical rect. Still emit a new packet and source
        # timestamp on every admitted frame. Never rent memory from the driver.
        if self.options.compare_source and raw == self._previous_source:
            return self._packed
        self._packed = _bgra(self.av, ref.width, ref.height, raw.data,
                             pad_even=self.canvas is None, reuse=self._packed)
        if self.options.compare_source:
            self._change_seq, self._previous_source = ref.seq, raw
        return self._packed

    def encode(self, ref: FrameRef, raw: BgraFrame, rate=None) -> Video:
        _validate_source(ref, raw, self.options.display)
        frame = self._pack(ref, raw)
        if self.canvas:
            frame = self.canvas.render(frame, ref.seq)
        image = frame.reformat(format="yuv420p")
        rate = rate or Rate(self.options.fps, self.options.target_bitrate(ref.width, ref.height))
        try:
            return self._packet(image, ref, rate)
        except (self.av.error.FFmpegError, RuntimeError, ValueError, OSError) as error:
            self._fallback(error)
        # Retry the same immutable capture once with a new reference chain.
        return self._packet(image, ref, rate)

    def status(self, control):
        return VideoStatus(self.codec, self.fallback, control.rate.fps, control.rate.bitrate,
                           control.level, control.reason, control.skipped)


class _Opus:
    def __init__(self):
        self.av = _av()
        c = self.av.CodecContext.create("libopus", "w")
        c.sample_rate = PCM_RATE
        c.time_base = Fraction(1, c.sample_rate)
        c.layout = "mono"
        c.format = "s16"
        c.bit_rate = 48_000
        c.options = {"application": "lowdelay", "frame_duration": str(BLOCK_MS)}
        c.open()
        self.context = c

    def encode(self, seq, data):
        if len(data) != BLOCK_BYTES:
            raise ValueError("expected 20ms of mono 48 kHz PCM16LE")
        frame = self.av.AudioFrame(format="s16", layout="mono", samples=BLOCK_SAMPLES)
        frame.sample_rate = PCM_RATE
        frame.pts = (seq - 1) * BLOCK_SAMPLES
        frame.planes[0].update(data)
        packets = self.context.encode(frame)
        if len(packets) != 1:
            raise RuntimeError("Opus encoder did not produce one packet per block")
        return bytes(packets[0])


@dataclass(frozen=True, slots=True)
class AvEncoder:
    """One H.264 AU per Video, one raw Opus packet per Audio. Only auto can fall back."""

    fps: int = DEFAULT_FPS
    bitrate: int | None = None
    video_codec: str = "auto"
    adaptive: bool = True
    compare_source: bool = True
    nvenc_preset: str = "p3"
    display: Geometry | None = None
    parallel_scale: bool = True

    def __post_init__(self):
        if (type(self.fps) is not int or not 1 <= self.fps <= 240
                or self.bitrate is not None and (type(self.bitrate) is not int or self.bitrate <= 0)):
            raise ValueError("invalid frame rate or bitrate")
        if self.display is not None and not isinstance(self.display, Geometry):
            raise ValueError("invalid desktop geometry")
        if type(self.parallel_scale) is not bool:
            raise ValueError("parallel_scale must be boolean")
        if self.nvenc_preset not in ("p1", "p3"):
            raise ValueError("unsupported NVENC preset")
        if type(self.adaptive) is not bool or type(self.compare_source) is not bool:
            raise ValueError("adaptive and compare_source must be boolean")
        if self.video_codec not in ("auto", "libx264", "h264_nvenc"):
            raise ValueError("unsupported H.264 encoder")

    def encoded_size(self, width, height):
        """Map physical dimensions to the explicitly selected H.264 profile."""
        if self.display is None:
            return width + width % 2, height + height % 2
        if self.display.bounds[2:] != (width, height):
            raise ValueError("capture differs from negotiated desktop")
        return self.display.transport_size

    def target_bitrate(self, width, height):
        """A configured value is absolute. Otherwise budget for the encoded canvas."""
        width, height = self.encoded_size(width, height)
        if self.bitrate is not None:
            return self.bitrate
        area = width * height
        return round(5_000_000 * max(0.6, min(4, area / (1920 * 1080))))

    def check_media(self):
        """Offline, one independently decodable synthetic block per track."""
        av = _av()
        video = _H264(replace(self, display=None))
        ref = FrameRef(Scope("local-media", 1), 1, "synthetic", 1, 320, 180)
        raw = BgraFrame(bytes(320 * 180 * 4), (0, 0, 320, 180))
        packet = video.encode(ref, raw)
        frames = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
        if len(frames) != 1 or (frames[0].width, frames[0].height) != (ref.width, ref.height):
            raise RuntimeError("unexpected synthetic H.264 frame")
        encoded = _Opus().encode(1, bytes(BLOCK_BYTES))
        decoder = av.CodecContext.create("opus", "r")
        decoder.sample_rate = PCM_RATE
        decoder.layout = "mono"
        blocks = decoder.decode(av.Packet(encoded))
        if len(blocks) != 1 or blocks[0].samples != BLOCK_SAMPLES or blocks[0].sample_rate != PCM_RATE:
            raise RuntimeError("unexpected synthetic Opus duration")
        return dict(h264=video.codec, fallback=bool(video.fallback), opus_samples=blocks[0].samples)

    async def probe(self) -> VideoStatus:
        """Open and encode an isolated synthetic frame off the asyncio thread."""
        # Probe exactly the negotiated codec size without allocating an
        # unbounded physical desktop or manufacturing a desktop reference.
        size = self.display.transport_size if self.display else (320, 180)
        codec = await asyncio.to_thread(_H264, replace(self, display=None))
        ref = FrameRef(Scope("codec-probe", 1), 1, "synthetic", 1, *size)
        raw = BgraFrame(bytes(size[0] * size[1] * 4), (0, 0, *size))
        await asyncio.to_thread(codec.encode, ref, raw)
        return codec.status(Adaptation(self.fps, codec.options.target_bitrate(*size)))

    async def video(self, frames: AsyncIterator[tuple[FrameRef, BgraFrame]], *,
                    feedback=None, status=None, initial=None) -> AsyncIterator[Video]:
        codec = initial
        previous = reported = None
        report_ns = 0
        control = None
        async with managed_stream(frames):
            async for ref, raw in frames:
                if previous is not None and (
                    previous.scope != ref.scope or previous.seq >= ref.seq or
                    previous.captured_ns >= ref.captured_ns
                ):
                    raise ValueError("video stream changed scope or lost ordering")
                # A skipped candidate must not hide a changed desktop.
                if self.display is not None or isinstance(raw, BgraFrame):
                    _validate_source(ref, raw, self.display)
                if previous is None or (previous.width, previous.height) != (ref.width, ref.height):
                    control = Adaptation(self.fps, self.target_bitrate(ref.width, ref.height))
                    reported = None
                previous = ref
                now = perf_counter_ns()
                if self.adaptive and feedback is not None:
                    control.update(now, feedback())
                    if not control.admit(ref.captured_ns):
                        continue
                if codec is None:
                    codec = await asyncio.to_thread(_H264, self)
                packet = await asyncio.to_thread(codec.encode, ref, raw, control.rate)
                if status is not None:
                    current = codec.status(control)
                    if (reported is None or reported.codec != current.codec
                            or reported.level != current.level or now - report_ns >= 1_000_000_000):
                        status(current)
                        reported, report_ns = current, now
                yield packet

    async def audio(self, scope: Scope, samples: AsyncIterator[tuple[int, bytes]]) -> AsyncIterator[Audio]:
        previous = None
        seq = 0
        async with managed_stream(samples):
            # Both start after the ASR gate. Never delay capture to make a
            # cold encoder appear faster, or discard the original sample clock.
            opening = asyncio.create_task(asyncio.to_thread(_Opus))
            try:
                async for ns, data in samples:
                    slot = getattr(data, "seq", seq + 1)
                    if slot <= seq or (previous is not None and ns <= previous):
                        raise ValueError("audio stream lost ordering")
                    previous, seq = ns, slot
                    codec = await opening
                    packet = await asyncio.to_thread(codec.encode, seq, data)
                    yield Audio(scope, seq, ns, BLOCK_NS, packet,
                                discontinuity=getattr(data, "discontinuity", 0))
            finally:
                # The device might stop or fail before delivering its first sample.
                opening.cancel()
                await asyncio.gather(opening, return_exceptions=True)


class SessionEncoder:
    """A single grant owns the first H.264 context. Restarts always get a new one."""

    @classmethod
    def for_offer(cls, encoder: AvEncoder, offer):
        """Resolve the shared canvas and optional warmup without touching a native device."""
        if offer.transport == "canvas":
            encoder = replace(encoder, display=Geometry(offer.monitors, offer.preferences.scale))
        if not (offer.grant.video and offer.grant.audio):
            return encoder, None
        left, top, right, bottom = zip(*offer.monitors)
        session = cls(encoder, max(right) - min(left), max(bottom) - min(top))
        return session, session.prepare

    def __init__(self, options: AvEncoder, width: int, height: int):
        self.options = options
        self.size = width, height
        self.audio = options.audio
        self._initial = None

    def _open(self):
        codec = _H264(self.options)
        codec.prepare(*self.size)
        return codec

    async def prepare(self):
        try:
            self._initial = await asyncio.to_thread(self._open)
        except (OSError, ValueError, RuntimeError):
            # A failed optimization must not disable audio. The video sender
            # still owns retries and reports the actual codec error if it persists.
            pass

    def video(self, frames, *, feedback=None, status=None):
        initial, self._initial = self._initial, None
        return self.options.video(frames, feedback=feedback, status=status, initial=initial)
