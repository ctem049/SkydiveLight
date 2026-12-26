"""Real synthetic H.264 and optional WebRTC loopback. No desktop or input device."""

import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

from client.media.av import AvEncoder, BgraFrame, _Canvas, _H264
from client.media.rate import Rate
from server.media.av import Receiver, VideoDecoder
from server.observation.display import Display
from server.observation.live import Latest, to_source
from shared.events import Action, Basis, FrameRef, Grant, Scope
from shared.protocol.desktop import DesktopOffer
from shared.protocol.geometry import Geometry
from shared.protocol.preferences import Preferences, SCALES

SCOPE = Scope("synthetic-geometry", 2)
GRANT = Grant(SCOPE, True, False, True, False)
UHD = ((0, 0, 3840, 2160),)
PAIR = ((-2000, 0, -80, 1080), (0, 0, 1920, 1080))


def fixture_offer(grant, display, canvas):
    prefs = Preferences("QWEN", "zh", 2.0, True, display.scale, 64)
    return DesktopOffer(grant, display.monitors, *([False] * 8), preferences=prefs,
                        transport="canvas" if canvas else "source")


def fixture(display, seq=1):
    x, y, w, h = display.bounds
    ref = FrameRef(SCOPE, seq, f"capture-{seq}", seq * 33_333_333, w, h)
    return ref, BgraFrame(b"\x1e\x33\xdf\x00" * w * h, (x, y, x+w, y+h))


async def stream(*values):
    for value in values:
        yield value


def encoder(display):
    return AvEncoder(display=Geometry(display.monitors, display.scale), video_codec="libx264")


class Budget(unittest.TestCase):
    def test_auto_preserves_content_aspect_and_matches_nearest_grid_budget(self):
        for w, h in ((1920, 1080), (3440, 1440), (2560, 1600), (5120, 1440),
                     (3840, 2160), (1080, 1920), (1273, 831), (211, 309),
                     (1536, 1536), (4320, 7680), (18000, 1081)):
            with self.subTest(size=(w, h)):
                screen = ((-w, -13, 0, h-13),)
                display = Display(screen, "auto")
                self.assertEqual(Geometry(screen, "auto").transport_size, display.grid)
                _, _, x, y = display.viewport
                self.assertLessEqual(x, w)
                self.assertLessEqual(y, h)
                self.assertLessEqual(abs(x*h - y*w), max(w, h) / 2)
                if w*h < 900000:
                    self.assertEqual((x, y), (w, h))
                def cost(n):
                    m = max(1, int(n * min(w, h) / max(w, h) + .5))
                    area = max(4, (n+31)//32) * max(4, (m+31)//32)
                    return abs(area - 920), -n
                best = min(range(1, min(8192, max(w, h)) + 1), key=cost)
                self.assertEqual(max(x, y), best)
                self.assertEqual(cost(best)[0], abs(display.grid[0]*display.grid[1]//1024 - 920))
                for a, b in ((0, 0), (x//2, y//2), (x-1, y-1)):
                    px, py = display.point(a, b)
                    self.assertAlmostEqual((px+.5)*x/w, a+.5, delta=.501)
                    self.assertAlmostEqual((py+.5)*y/h, b+.5, delta=.501)
                for point in ((x, 0), (0, y)):
                    with self.assertRaises(ValueError):
                        display.point(*point)
        display = Display(PAIR, "auto")
        with self.assertRaisesRegex(ValueError, "monitor gap"):
            display.point(display.viewport[2]//2, 10)

    def test_auto_source_and_canvas_share_a_grid(self):
        if not find_spec("av"):
            self.skipTest("uses the optional PyAV dependency")
        import av
        from server.media.av import project
        for w, h in ((3441, 1439), (960, 1697), (511, 769)):
            display = Display(((0, 0, w, h),), "auto")
            ref, _ = fixture(display)
            src = av.VideoFrame(w+w%2, h+h%2, "yuv420p")
            rgb = project(src, ref, display, transport="source")
            self.assertEqual((rgb.width, rgb.height), display.grid)
            self.assertEqual(display.bind(ref, rgb).content, display.content)

    def test_target_uses_the_encoded_area(self):
        expected = {
            "auto": (1280, 736),
            "fixed": (1920, 1080), "1/1": (3840, 2176), "3/4": (2880, 1632),
            "2/3": (2560, 1440), "1/2": (1920, 1088), "1/3": (1280, 736), "1/4": (960, 544),
        }
        for scale in SCALES:
            codec = encoder(Display(UHD, scale))
            self.assertEqual(codec.encoded_size(3840, 2160), expected[scale])
            w, h = expected[scale]
            target = min(20_000_000, max(3_000_000, round(w*h * 5_000_000 / 2073600)))
            self.assertEqual(codec.target_bitrate(3840, 2160), target)
            self.assertEqual(replace(codec, bitrate=4_100_000).target_bitrate(3840, 2160), 4_100_000)
        self.assertEqual(AvEncoder().target_bitrate(3840, 2160), 20_000_000)
        self.assertEqual(AvEncoder().encoded_size(511, 769), (512, 770))

    def test_reject_unknown_modes_and_changed_source(self):
        layout = Display(UHD)
        with self.assertRaises(ValueError):
            AvEncoder(display=UHD)
        with self.assertRaises(ValueError):
            AvEncoder(parallel_scale=1)
        with self.assertRaises(ValueError):
            encoder(layout).encoded_size(1920, 1080)
        with self.assertRaises(ValueError):
            Receiver(GRANT, None, layout, transport="detect")


@unittest.skipUnless(find_spec("av"), "uses the optional PyAV dependency")
class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_canvas_size_source_ref_color_padding_and_rate(self):
        import av

        for monitors, scale in ((UHD, "fixed"), (UHD, "1/2"), (UHD, "1/4"), (UHD, "auto"),
                                (((0, 0, 3440, 1440),), "auto"),
                                (((0, 0, 1080, 1920),), "auto"),
                                (((-540, -20, -27, 749),), "2/3"),
                                (((0, 0, 3441, 1439),), "fixed")):
            with self.subTest(scale=scale, monitors=monitors):
                display = Display(monitors, scale)
                ref, raw = fixture(display)
                codec = encoder(display)
                statuses = []
                packet, = [v async for v in codec.video(stream((ref, raw)), status=statuses.append)]
                self.assertIs(packet.frame, ref)
                self.assertEqual(packet.source_change_seq, ref.seq)
                self.assertEqual(statuses[0].bitrate, codec.target_bitrate(ref.width, ref.height))
                pic, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
                self.assertEqual((pic.width, pic.height), display.transport_size)
                receiver = Receiver(GRANT, None, display, transport="canvas", interpolation="LANCZOS")
                rgb = await receiver.decode(packet)
                view = display.bind(ref, rgb)
                self.assertEqual((rgb.width, rgb.height), display.grid)
                # The active center excludes the right and bottom alignment bars.
                x = view.content.x + view.content.width // 2
                y = view.content.y + view.content.height // 2
                offset = (y * rgb.width + x) * 3
                self.assertGreater(rgb.pixels[offset], 185)
                self.assertLess(rgb.pixels[offset+2], 60)
                sx, sy = to_source(view, x, y)
                self.assertLessEqual(abs(sx-ref.width//2), 3)
                self.assertLessEqual(abs(sy-ref.height//2), 3)
                if display.content.y:
                    self.assertLess(max(rgb.pixels[:3]), 12)
                    with self.assertRaises(ValueError):
                        to_source(view, x, 0)
                if display.content.height < rgb.height:
                    self.assertLess(max(rgb.pixels[-3:]), 12)
                    with self.assertRaises(ValueError):
                        to_source(view, x, rgb.height-1)

    async def test_same_geometry_different_profile_never_autodetected(self):
        display = Display(((-20, -70, 1007, 693),), "1/2")
        ref, raw = fixture(display)
        output = {}
        for profile, codec in (("source", AvEncoder(video_codec="libx264")),
                               ("canvas", encoder(display))):
            packet, = [v async for v in codec.video(stream((ref, raw)))]
            rgb = await VideoDecoder(GRANT, display, transport=profile)(packet)
            output[profile] = display.bind(ref, rgb)
            other = "canvas" if profile == "source" else "source"
            with self.assertRaisesRegex(ValueError, "geometry"):
                await VideoDecoder(GRANT, display, transport=other)(packet)
            with self.assertRaises(PermissionError):
                await VideoDecoder(replace(GRANT, video=False), display, transport=profile)(packet)
            with self.assertRaisesRegex(ValueError, "target"):
                await VideoDecoder(GRANT, display, transport=profile)(
                    replace(packet, frame=replace(ref, width=ref.width+1)))
        for xy in ((0, 0), (31, 42), (513, 381)):
            self.assertEqual(to_source(output["canvas"], *xy), to_source(output["source"], *xy))

    def test_parallel_and_serial_use_the_selected_filter_before_padding(self):
        import av
        from random import Random

        for scale, kernel in (("fixed", "BILINEAR"), ("1/2", "LANCZOS")):
            layout = Display(((0, 0, 1027, 763),), scale)
            frame = av.VideoFrame(1027, 763, "bgra")
            plane = frame.planes[0]
            plane.update(Random(17).randbytes(plane.buffer_size))
            x, y, width, height = layout.viewport
            reference = frame.reformat(width=width, height=height, format="bgra", interpolation=kernel)
            src = reference.planes[0]
            for parallel in (False, True):
                scaler = _Canvas(av, layout, parallel)
                for seq in (7, 19):
                    result = scaler.render(frame, seq)
                    self.assertEqual(scaler.parallel, parallel)
                    self.assertEqual((result.width, result.height), layout.transport_size)
                    dst = result.planes[0]
                    for row in range(height):
                        a, b = row * src.line_size, (row + y) * dst.line_size + x * 4
                        self.assertEqual(memoryview(src)[a:a+4*width], memoryview(dst)[b:b+4*width])

    def test_failed_or_delayed_filter_retries_the_same_input_in_serial(self):
        import av
        from unittest.mock import Mock

        layout = Display(((0, 0, 640, 512),), "1/2")
        frame = av.VideoFrame(640, 512, "bgra")
        frame.planes[0].update(bytes([139]) * frame.planes[0].buffer_size)
        previous = av.VideoFrame(320, 256, "bgra")
        previous.pts = 1
        late = Mock()
        late.pull.return_value = previous
        expected = _Canvas(av, layout, False).render(frame, 2)
        for failure in (RuntimeError("no scale filter"), late):
            scaler = _Canvas(av, layout, True)
            with patch.object(scaler, "_open", side_effect=[failure]) as opened:
                for seq in (2, 3):
                    actual = scaler.render(frame, seq)
                    self.assertEqual(bytes(actual.planes[0]), bytes(expected.planes[0]))
                self.assertFalse(scaler.parallel)
                self.assertIsNone(scaler.graph)
                opened.assert_called_once()

    def test_scaler_carries_original_timestamps_across_codec_rate_changes(self):
        import av

        layout = Display(((0, 0, 1024, 768),), "1/2")
        codec = _H264(encoder(layout))
        for seq, fps in ((1, 30), (17, 15), (44, 6), (72, 30)):
            ref, raw = fixture(layout, seq)
            packet = codec.encode(ref, raw, Rate(fps, 1_000_000))
            image, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
            self.assertTrue(image.key_frame)
            self.assertEqual((image.width, image.height), layout.transport_size)
            self.assertEqual(packet.frame, ref)
            self.assertTrue(codec.canvas.parallel)

    async def test_source_validation_precedes_adaptive_drop(self):
        display = Display(((0, 0, 640, 480),), "1/2")
        ref, raw = fixture(display)
        shifted = replace(raw, rect=(1, 0, 641, 480))
        with patch("client.media.av.Adaptation.update"), patch(
                "client.media.av.Adaptation.admit", return_value=False) as admit:
            with self.assertRaisesRegex(ValueError, "negotiated desktop"):
                await anext(encoder(display).video(stream((ref, shifted)), feedback=lambda: None))
            admit.assert_not_called()

    async def test_change_marker_before_scaling_and_layout_rejections(self):
        display = Display(((-1, 17, 1023, 1041),), "1/4")
        ref, raw = fixture(display)
        changed = replace(raw, data=bytes([raw.data[0] ^ 1]) + raw.data[1:])
        codec = encoder(display)
        samples = [(replace(ref, seq=n, captured_ns=n * 33_333_333, capture_id=f"c{n}"), data)
                   for n, data in enumerate((raw, raw, changed), 1)]
        packets = [p async for p in codec.video(stream(*samples))]
        self.assertEqual([p.source_change_seq for p in packets], [1, 1, 3])
        self.assertEqual([p.frame for p in packets], [r for r, _ in samples])
        for stale in (replace(raw, rect=(0, 17, 1024, 1041)), replace(raw, rect=(-1, 0, 1023, 1024))):
            with self.assertRaisesRegex(ValueError, "negotiated desktop"):
                await anext(codec.video(stream((ref, stale))))
        status = await codec.probe()
        self.assertEqual(status.bitrate, 3_000_000)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("cryptography") and find_spec("numpy"),
                         "optional isolated libdatachannel and test CA")
    async def test_real_loopback_dual_monitor_coordinate_and_action_basis(self):
        from tests.server.fakes import frame_clock
        from client.input import InputExecutor
        from tests.rtc.loopback import loopback
        from tests.windows_input.fakes import Device

        display = Display(PAIR, "1/2")
        offer = fixture_offer(GRANT, display, True)
        async with loopback(offer) as (client, peer), asyncio.timeout(5):
            receiver = Receiver(GRANT, peer, display, transport=offer.transport)
            latest = Latest(SCOPE, receiver.decode, display=display)
            ref, raw = fixture(display, seq=17)
            packet, = [v async for v in encoder(display).video(stream((ref, raw)))]
            await client.send_video(packet)
            received = await anext(peer.video())
            self.assertEqual(received.frame, ref)
            await latest.ingest(received)
            view = latest.select(after_seq=16)
            self.assertEqual(view.source, ref)
            self.assertEqual(view.source_change_seq, 17)
            self.assertEqual(to_source(view, 83, 97), (167, 195))
            self.assertEqual(to_source(view, 1050, 97), (2101, 195))
            with self.assertRaisesRegex(ValueError, "monitor gap"):
                to_source(view, 980, 97)
            with self.assertRaisesRegex(ValueError, "outside"):
                to_source(view, 1983, 540)
            # Real command/receipt path, only the in-memory recording device.
            device = Device()
            executor = InputExecutor(GRANT, device, clock=frame_clock())
            self.addAsyncCleanup(executor.aclose)
            self.assertTrue(executor.bind(ref, PAIR))
            command = Action("op/1", 0, Basis("request", 2, view.source), "click",
                             '{"x":2101,"y":195}')
            await peer.dispatch(command)
            delivered = await anext(client.commands())
            self.assertEqual(delivered, command)
            executor.submit(delivered)
            events = executor.receipts()
            result = await anext(events)
            self.assertEqual(result.status, "completed")
            await client.report(result)
            self.assertEqual(await anext(peer.events()), result)
            self.assertEqual(device.events, [("move", 101, 195), ("down", 1), ("up", 1)])
            # Same outer box, changed layout. Never execute an older binding.
            new_layout = ((-2000, 0, -100, 1080), (0, 0, 1920, 1080))
            next_ref = replace(ref, seq=18, capture_id="rebound", captured_ns=ref.captured_ns+1)
            self.assertTrue(executor.bind(next_ref, new_layout))
            executor.submit(replace(command, action_id="op/2"))
            self.assertEqual((await anext(events)).status, "not_sent")
            self.assertEqual(len(device.events), 3)
