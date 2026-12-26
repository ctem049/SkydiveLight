"""Only generated captures. No installed accelerators needed by this module."""

from importlib.util import find_spec
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from client.media.av import AvEncoder, SessionEncoder, _H264
from client.media.rate import Adaptation, SECOND
from tests.windows_capture.test_codecs import frame, items


def sample(sent=0, ready=None, gaps=0, queued=0, delay=None):
    return SimpleNamespace(sent=sent, ready=ready, gaps=gaps,
                           queued_bytes=queued, ready_roundtrip_ns=delay)


class Controller(unittest.TestCase):
    def test_default_area_budget_and_explicit_profile(self):
        encoder = AvEncoder()
        self.assertEqual(encoder.nvenc_preset, "p3")
        for size, target in [((640, 360), 3_000_000), ((1920, 1080), 5_000_000),
                             ((3840, 2160), 20_000_000), ((5120, 2160), 20_000_000)]:
            self.assertEqual(encoder.target_bitrate(*size), target)
        rates = Adaptation(30, encoder.target_bitrate(1920, 1080)).rates
        self.assertEqual([(r.fps, r.bitrate) for r in rates],
                         [(30, 5000000), (15, 2100000), (10, 1000000), (6, 500000)])
        explicit = AvEncoder(bitrate=8_000_000, nvenc_preset="p1")
        self.assertEqual(explicit.target_bitrate(3840, 2160), 8_000_000)
        with self.assertRaises(ValueError):
            AvEncoder(nvenc_preset="bad")

    def test_congestion_and_recovery_with_historical_losses(self):
        controller = Adaptation(30, 8_000_000)
        controller.update(0, sample(0, 0))
        for t in range(1, 4):
            controller.update(t * SECOND, sample(30*t, 15*t))
            self.assertEqual(controller.level, t)
            self.assertEqual(controller.reason, "decode_deficit")
        self.assertEqual((controller.rate.fps, controller.rate.bitrate), (6, 800_000))
        for t in range(1, 19):
            controller.update((3+t) * SECOND, sample(90+6*t, 45+6*t))
            self.assertEqual(controller.level, 3-t//6)
        self.assertEqual(controller.reason, "recovered")

    def test_missing_reports_gaps_and_backlog(self):
        controller = Adaptation(20, 4_000_000)
        for t in range(15):
            controller.update(t * SECOND, sample(20*t))
        self.assertEqual(controller.level, 0)
        controller.update(15 * SECOND, sample(300, gaps=1))
        self.assertEqual(controller.reason, "video_gap")
        controller.update(16 * SECOND, sample(315, gaps=1, queued=50_000))
        self.assertEqual(controller.reason, "backlog")
        for t in range(17, 23):
            controller.update(t * SECOND, sample(315+(t-16)*10, gaps=1))
        self.assertEqual(controller.level, 1)

    def test_delay_requires_sustained_growth_above_floor(self):
        controller = Adaptation(30, 8_000_000)
        for t in range(61):
            delay = 340_000_000 if t == 5 or t > 30 else 200_000_000
            controller.update(t * SECOND // 30, sample(t, t, delay=delay))
            self.assertEqual(controller.level, int(t == 60))
        self.assertEqual(controller.reason, "ready_roundtrip")

    def test_independent_echo_and_decode_recovery(self):
        for field, label in (("media_rtt_ns", "media_rtt"), ("control_rtt_ns", "control_rtt"),
                             ("ready_roundtrip_ns", "ready_roundtrip")):
            with self.subTest(field=field):
                c = Adaptation(30, 5_000_000)
                for n in range(211):
                    f = sample(n, n)
                    setattr(f, field, (200 if 1 <= n <= 30 else 30) * 1_000_000)
                    c.update(n*SECOND//30, f)
                    if n == 30:
                        self.assertEqual(c.reason, label)
                    self.assertEqual(c.level, int(30 <= n < 210))
                self.assertEqual(c.reason, "recovered")

    def test_blocked_first_frame_without_control_or_metadata_congestion(self):
        c = Adaptation(30, 5_000_000)
        for n in range(281):
            f = sample(n, n if n > 100 else None)
            f.awaiting_ready_ns = n*SECOND//10 if n <= 100 else 0
            f.control_rtt_ns = f.media_rtt_ns = 1_000_000
            c.update(n*SECOND//10, f)
            if n <= 100:
                self.assertEqual(c.level, min(3, n//10))
                if n >= 10:
                    self.assertEqual(c.reason, "awaiting_ready")
        self.assertEqual(c.level, 0)

    def test_throttle_only_degraded_video(self):
        for level, expected in enumerate((30, 15, 10, 6)):
            controller = Adaptation(30, 8_000_000)
            controller.level = level
            sent = sum(controller.admit(i*SECOND//30) for i in range(30))
            self.assertEqual(sent, expected)
            self.assertEqual(30 - controller.skipped, sent)

    def test_invalid_config(self):
        for params in (dict(video_codec="magic"), dict(adaptive="off"),
                       dict(bitrate=-1), dict(fps=0)):
            with self.assertRaises(ValueError):
                AvEncoder(**params)


@unittest.skipUnless(find_spec("av"), "optional PyAV")
class EncoderPolicies(unittest.IsolatedAsyncioTestCase):
    async def test_prepared_context_is_grant_local_and_first_packet_is_independent(self):
        import av
        from shared.protocol.geometry import Geometry
        opens = []
        original = _H264._open

        def count(codec, width, height, rate):
            opens.append((width, height))
            return original(codec, width, height, rate)

        display = Geometry(((-7, 0, 153, 90),), "fixed")
        config = AvEncoder(video_codec="libx264", display=display)
        with patch.object(_H264, "_open", count):
            for attempt in range(2):
                stream = SessionEncoder(config, 160, 90)
                await stream.prepare()
                self.assertEqual(len(opens), 2 * attempt + 1)
                for restart in range(2):
                    source = frame(17 + restart)
                    packet, = [v async for v in stream.video(items(source))]
                    self.assertEqual(opens, [display.transport_size] * (2 * attempt + 1 + restart))
                    self.assertEqual(packet.frame, source[0])
                    image, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
                    self.assertTrue(image.key_frame)

    async def test_prepared_encoder_respects_fallback_policy(self):
        original = _H264._open

        def cpu_only(codec, *args):
            if codec.codec == "h264_nvenc":
                raise OSError("driver unavailable")
            return original(codec, *args)

        with patch.object(_H264, "_open", cpu_only):
            auto = SessionEncoder(AvEncoder(), 160, 90)
            await auto.prepare()
            status = []
            frames = [p async for p in auto.video(items(frame(1)), status=status.append)]
            self.assertEqual(len(frames), 1)
            self.assertEqual((status[0].codec, status[0].fallback), ("libx264", "h264_nvenc:OSError"))
            fixed = SessionEncoder(AvEncoder(video_codec="h264_nvenc"), 160, 90)
            await fixed.prepare()
            with self.assertRaisesRegex(OSError, "driver unavailable"):
                await anext(fixed.video(items(frame(1))))

    async def test_source_change_is_exact_and_survives_an_encoded_frame_gap(self):
        ref, raw = frame(1)
        one_pixel = replace(raw, data=b"0" + raw.data[1:])
        moved = replace(one_pixel, rect=(0, 0, ref.width, ref.height))
        frames = [(frame(seq)[0], pixels)
                  for seq, pixels in ((1, raw), (4, raw), (7, one_pixel), (8, moved))]
        for enabled in (True, False):
            codec = AvEncoder(video_codec="libx264", compare_source=enabled)
            packets = [packet async for packet in codec.video(items(*frames))]
            self.assertEqual([p.frame for p in packets], [item[0] for item in frames])
            self.assertEqual([p.source_change_seq for p in packets],
                             [1, 1, 7, 8] if enabled else [None] * 4)

    async def test_buffered_encoder_is_classified_for_new_chain(self):
        from client.media import TransientEncodeError

        delayed = Mock()
        delayed.encode.return_value = []
        with patch.object(_H264, "_open", return_value=delayed):
            with self.assertRaises(TransientEncodeError):
                await AvEncoder(video_codec="libx264").probe()
        self.assertEqual(delayed.encode.call_count, 1)

    async def test_auto_startup_fallback_and_pin(self):
        old = _H264._open
        attempts = []

        def unavailable(self, *args):
            attempts.append(self.codec)
            if self.codec == "h264_nvenc":
                raise OSError("mock driver")
            return old(self, *args)

        with patch.object(_H264, "_open", unavailable):
            status = await AvEncoder().probe()
            self.assertEqual(status.codec, "libx264")
            self.assertEqual(status.fallback, "h264_nvenc:OSError")
            self.assertEqual(attempts, ["h264_nvenc", "libx264"])
            with self.assertRaisesRegex(OSError, "mock driver"):
                await AvEncoder(video_codec="h264_nvenc").probe()
            self.assertEqual(attempts[-1], "h264_nvenc")

    async def test_midstream_failure_retries_exact_source_once(self):
        import av
        old = _H264._open

        class FailsAfterOneFrame:
            def encode(self, image):
                if image.pts == 1:
                    return self.real.encode(image)
                raise RuntimeError("device lost")

        def substitute(self, *args):
            if self.codec != "h264_nvenc":
                return old(self, *args)
            fake = FailsAfterOneFrame()
            fake.real = old(_H264(AvEncoder(video_codec="libx264")), *args)
            return fake

        statuses = []
        with patch.object(_H264, "_open", substitute):
            source = [frame(i) for i in (1, 9, 10)]
            packets = [p async for p in AvEncoder().video(items(*source), status=statuses.append)]
        self.assertEqual([p.frame for p in packets], [r for r, _ in source])
        self.assertEqual((statuses[0].codec, statuses[-1].codec), ("h264_nvenc", "libx264"))
        decoder = av.CodecContext.create("h264", "r")
        decoded, = decoder.decode(av.Packet(packets[1].data))
        self.assertTrue(decoded.key_frame)

    async def test_real_software_idr_across_rate_change_disable_and_restore(self):
        import av
        source = [frame(i) for i in range(1, 211)]
        disabled = AvEncoder(video_codec="libx264", adaptive=False)
        probe = Mock(side_effect=AssertionError("unexpected feedback"))
        baseline = [v async for v in disabled.video(items(*source), feedback=probe)]
        self.assertEqual(len(baseline), len(source))

        statuses = []
        reports = [sample(i, gaps=int(i >= 25)) for i in range(len(source))]
        with patch("client.media.av.perf_counter_ns", side_effect=[i*40_000_000 for i in range(len(source))]):
            enabled = AvEncoder(video_codec="libx264")
            stream = enabled.video(items(*source), feedback=iter(reports).__next__, status=statuses.append)
            packets = [v async for v in stream]
        self.assertLess(len(packets), len(source))
        self.assertEqual([s.level for s in statuses], [0, 1, 1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(statuses[-1].skipped, len(source) - len(packets))
        for v in packets:
            self.assertEqual(v.frame, source[v.frame.seq - 1][0])
            if v.frame.seq in (1, 26, 176):
                decoder = av.CodecContext.create("h264", "r")
                image, = decoder.decode(av.Packet(v.data))
                self.assertTrue(image.key_frame)
