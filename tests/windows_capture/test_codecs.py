from dataclasses import replace
from importlib.util import find_spec
import math
import struct
import unittest
from unittest.mock import patch

from client.media.av import AvEncoder, BgraFrame, PcmBlock
from shared.events import FrameRef, Scope
from shared.protocol.geometry import Geometry

SCOPE = Scope("codecs", 1)


async def items(*values):
    for value in values:
        yield value


def frame(seq, w=160, h=90, color=b"\x20\x30\xe0\xff"):
    ref = FrameRef(SCOPE, seq, f"c{seq}", seq * 40_000_000, w, h)
    return ref, BgraFrame(color * w * h, (-7, 0, w - 7, h))


@unittest.skipUnless(find_spec("av"), "optional PyAV codec package")
class Codecs(unittest.IsolatedAsyncioTestCase):
    def test_reused_surface_matches_fresh_encoding_and_keeps_source_identity(self):
        from client.media.av import _H264, _bgra
        from client.media.rate import Rate

        # Includes repeated captures, a one-pixel update, and a forced IDR on rate change.
        for display in (None, Geometry(((-7, 0, 633, 480),), "1/2")):
            for compare in (True, False):
                config = AvEncoder(video_codec="libx264", display=display, compare_source=compare)
                fresh, reuse = _H264(config), _H264(config)
                last = None
                for seq in range(1, 7):
                    size = (640, 480) if display else ((163, 95) if seq < 5 else (164, 96))
                    ref, raw = frame(seq, *size)
                    if seq in (3, 4):
                        raw = replace(raw, data=b"0" + raw.data[1:])
                    rate = Rate(30 if seq < 4 else 15, 1_000_000)
                    fresh._packed = fresh._previous_source = None
                    a, b = fresh.encode(ref, raw, rate), reuse.encode(ref, raw, rate)
                    self.assertEqual(a.data, b.data)
                    self.assertEqual(b.frame, ref)
                    if raw != last:
                        changed = seq
                    self.assertEqual(b.source_change_seq, changed if compare else None)
                    if last is not None:
                        self.assertIs(reuse._packed, surface)
                    last, surface = raw, reuse._packed

        with patch("client.media.av._bgra", wraps=_bgra) as pack:
            codec = _H264(AvEncoder(video_codec="libx264"))
            for seq in (1, 2, 4):
                codec.encode(*frame(seq))
            pack.assert_called_once()

    async def test_opus_preparation_overlaps_capture_without_losing_first_slot(self):
        import asyncio
        from client.media.av import _Opus
        from threading import Event

        loop = asyncio.get_running_loop()
        opened, captured = asyncio.Event(), Event()

        def opening():
            loop.call_soon_threadsafe(opened.set)
            if not captured.wait(2):
                raise AssertionError("capture waited for encoder")
            return _Opus()

        async def source():
            captured.set()
            await asyncio.wait_for(opened.wait(), 1)
            yield 123, PcmBlock(bytes(1920), 4, 1)

        with patch("client.media.av._Opus", side_effect=opening):
            packet, = [p async for p in AvEncoder().audio(SCOPE, source())]
        self.assertEqual((packet.captured_ns, packet.seq, packet.discontinuity), (123, 4, 1))

    async def test_stop_before_capture_and_error_during_opus_open(self):
        from client.session.audio import AudioSender
        from threading import Lock

        async def source():
            self.fail("stopped device was read")
            yield

        sender = AudioSender(None, None, clock=lambda: 1, lock=Lock(),
                             age_ms=160, start_timeout=1, stall_timeout=1)
        samples = sender._meter(source(), lambda: False)
        self.assertEqual([p async for p in AvEncoder().audio(SCOPE, samples)], [])

        async def failed():
            raise OSError("device failure")
            yield

        with self.assertRaisesRegex(OSError, "device failure"):
            await anext(AvEncoder().audio(SCOPE, failed()))

    async def test_video_reordering_resize_padding_and_color(self):
        import av

        source = [frame(1), frame(3), frame(7, 163, 95), frame(8, 163, 95), frame(20)]
        encoded = [v async for v in AvEncoder().video(items(*source))]
        self.assertEqual([v.frame for v in encoded], [ref for ref, _ in source])
        decoder = av.CodecContext.create("h264", "r")
        for index, packet in enumerate(encoded):
            self.assertTrue(packet.data.startswith(b"\x00\x00\x00\x01"))
            image, = decoder.decode(av.Packet(packet.data))
            if index in (0, 2, 4):
                self.assertTrue(image.key_frame)
            self.assertEqual((image.width, image.height),
                             (164, 96) if index in (2, 3) else (160, 90))
            rgb = image.reformat(format="rgb24")
            pixels = bytes(rgb.planes[0])
            for offset in (0, (rgb.height - 1) * rgb.planes[0].line_size + (rgb.width - 1) * 3):
                self.assertTrue(all(abs(a - b) <= 10 for a, b in
                                    zip(pixels[offset:offset+3], (224, 48, 32))))

    async def test_periodic_random_access_and_headers(self):
        import av

        source = [frame(n) for n in range(1, 10)]
        frames = [v async for v in AvEncoder(fps=4).video(items(*source))]
        for i in (0, 4, 8):
            decoder = av.CodecContext.create("h264", "r")
            image, = decoder.decode(av.Packet(frames[i].data))
            self.assertTrue(image.key_frame)

    async def test_ultrawide_source_scales_to_real_software_idr(self):
        import av

        display = Geometry(((-9600, 0, 0, 1080), (0, 0, 9600, 1080)))
        codec = AvEncoder(video_codec="libx264", display=display)
        ref = FrameRef(SCOPE, 4, "panorama", 100, 19200, 1080)
        # An edge on each side of both tile joins, no application pixels.
        line = (bytes((0, 0, 255, 255)) * 8192 + bytes((0, 255, 0, 255)) * 8192
                + bytes((255, 0, 0, 255)) * (19200 - 16384))
        raw = BgraFrame(line * ref.height, (-9600, 0, 9600, 1080))
        packet, = [p async for p in codec.video(items((ref, raw)))]
        self.assertEqual(packet.frame, ref)
        image, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
        self.assertEqual((image.width, image.height), (1920, 1080))
        self.assertTrue(image.key_frame)
        pixels = image.reformat(format="rgb24").planes[0]
        row = bytes(pixels)[540 * pixels.line_size:541 * pixels.line_size]
        for x, band in ((810, 0), (830, 1), (1630, 1), (1650, 2)):
            self.assertGreater(row[x*3 + band], 220)

    async def test_opus_tone_and_audio_slots(self):
        import av

        tone = struct.pack("<960h", *(round(16000 * math.sin(i * math.pi / 48)) for i in range(960)))
        blocks = [(n * 20_000_000, PcmBlock(tone, n, 3 if n == 2 else 0)) for n in (1, 2, 4)]
        chunks = [a async for a in AvEncoder().audio(SCOPE, items(*blocks))]
        self.assertEqual([a.seq for a in chunks], [1, 2, 4])
        self.assertEqual([a.discontinuity for a in chunks], [0, 3, 0])
        decoder = av.CodecContext.create("opus", "r")
        decoder.sample_rate = 48_000
        decoder.layout = "mono"
        for chunk in chunks:
            self.assertEqual(chunk.duration_ns, 20_000_000)
            self.assertEqual(chunk.captured_ns, chunk.seq * 20_000_000)
            self.assertEqual(chunk.scope, SCOPE)
            sample, = decoder.decode(av.Packet(chunk.data))
            self.assertEqual((sample.sample_rate, sample.samples), (48_000, 960))
            self.assertGreater(sum(bytes(sample.planes[0])), 0)

    async def test_rejects_changed_geometry_scope_and_invalid_pcm(self):
        ref, raw = frame(1)
        with self.assertRaisesRegex(ValueError, "geometry"):
            await anext(AvEncoder().video(items((replace(ref, width=123), raw))))
        other, other_raw = frame(2)
        other = replace(other, scope=Scope("codecs", 2))
        with self.assertRaisesRegex(ValueError, "scope"):
            _ = [v async for v in AvEncoder().video(items((ref, raw), (other, other_raw)))]
        with self.assertRaisesRegex(ValueError, "PCM"):
            await anext(AvEncoder().audio(SCOPE, items((1, bytes(5)))))

    async def test_no_reuse_when_consumption_cancelled(self):
        closed = []

        async def source():
            try:
                yield frame(1)
                yield frame(2)
            finally:
                closed.append(True)

        stream = AvEncoder().video(source())
        await anext(stream)
        await stream.aclose()
        self.assertTrue(closed)
