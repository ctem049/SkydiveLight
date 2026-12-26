"""Real codec, CLI and IPC tests. All source data and model responses are synthetic."""
import asyncio
from importlib.util import find_spec
import os
import unittest

from client.media.av import AvEncoder, BgraFrame, PcmBlock
from client.session.offer import desktop_offer
from deployment.live import Endpoint, Settings
from deployment.resident import open_live
from inference.models import Model
from server.codex.transport import CLI
from server.media.av import Receiver, VideoDecoder
from server.observation.display import Display
from server.observation.live import Cadence
from server.runtime.audio import DecodedPCM
from shared.events import Audio, AudioBoundary, FrameRef, Video
from tests.integration.test_deployment import ENDPOINT
from tests.integration.test_resident_cli import resident, wait_for
from tests.integration.test_windows_session import BOUNDS, OPTIONS, Rig
from tests.server.fakes import GRANT, SCOPE, Peer, words


async def feed(*values):
    for value in values:
        yield value


def pattern(bounds=BOUNDS):
    l, t, r, b = bounds
    return BgraFrame(b"\x10\x30\xe0\xff" * ((r-l) * (b-t)), bounds)


@unittest.skipUnless(find_spec("av"), "requires optional PyAV codecs")
class MediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_odd_dimensions_letterbox_padding_and_frame_identity(self):
        source = (-511, 0, 2, 769)
        ref = FrameRef(SCOPE, 3, "test", 42, 513, 769)
        packet, = [v async for v in AvEncoder().video(feed((ref, pattern(source))))]
        for mode in ("fixed", "1/1", "1/2", "2/3"):
            display = Display((source,), mode)
            decoder = VideoDecoder(GRANT, display)
            rgb = await decoder(packet)
            self.assertEqual((rgb.width, rgb.height), display.grid)
            self.assertEqual(rgb.seq, ref.seq)
            view = display.bind(ref, rgb)
            mid = (rgb.width * (rgb.height // 2) + rgb.width // 2) * 3
            self.assertGreater(rgb.pixels[mid], 200)
            self.assertLess(rgb.pixels[mid + 2], 40)
            self.assertEqual(rgb.pixels[-3:], bytes(3))
            with self.assertRaises(ValueError):
                await decoder(packet)
            if mode == "fixed":
                self.assertGreater(view.content.x, 0)
                with self.assertRaises(ValueError):
                    display.point(0, 0)

    async def test_filter_selects_pixels_without_changing_source_or_geometry(self):
        source = (-511, 0, 2, 769)
        ref = FrameRef(SCOPE, 1, "filter", 42, 513, 769)
        ramp = bytes(v for x in range(513) for v in ((x * 79) % 256,) * 4)
        raw = BgraFrame(ramp * 769, source)
        encoder = AvEncoder(video_codec="libx264")
        packet, = [v async for v in encoder.video(feed((ref, raw)))]
        for scale in ("fixed", "1/2"):
            display = Display((source,), scale)
            plain = await Receiver(GRANT, Peer(), display).decode(packet)
            pixels = set()
            for kernel in ("BILINEAR", "BICUBIC", "LANCZOS"):
                receiver = Receiver(GRANT, Peer(), display, interpolation=kernel)
                rgb = await receiver.decode(packet)
                view = display.bind(ref, rgb)
                self.assertEqual(view.source, ref)
                self.assertEqual(view.content, display.content)
                self.assertEqual(rgb.pixels[-3:], bytes(3))
                if kernel == "BILINEAR":
                    self.assertEqual(rgb, plain)
                pixels.add(rgb.pixels)
            self.assertEqual(len(pixels), 3)
            with self.assertRaises(ValueError):
                Receiver(GRANT, Peer(), display, interpolation="unknown")

    async def test_opus_resample_gap_timing_and_corrupt_input(self):
        peer = Peer()
        stream = Receiver(GRANT, peer, ENDPOINT.display)
        chunks = [(n * 20_000_000, PcmBlock(b"\x10\x05" * 960, n)) for n in (1, 2, 5, 6)]
        a, b, c, d = [p async for p in AvEncoder().audio(SCOPE, feed(*chunks))]
        peer.audio.send(a, b, c, c, d, Audio(SCOPE, 7, 140_000_000, 20_000_000, b""), None)
        received = [p async for p in stream.audio()]
        self.assertEqual(stream.audio_errors, 1)
        self.assertEqual([p.seq for p in received], [1, 2, 5, 6])
        self.assertTrue(all(len(p.data) == 640 and p.captured_ns == p.seq * 20_000_000
                            for p in received))
        repaired = [p async for p in DecodedPCM(None).packets(feed(*received))]
        self.assertEqual([p.seq for p in repaired], list(range(1, 7)))
        self.assertEqual([p.data for p in repaired[2:4]], [bytes(640)] * 2)
        self.assertTrue(any(repaired[1].data))

    async def test_decoder_rejects_corruption_and_recovers_on_idr(self):
        decoder = VideoDecoder(GRANT, ENDPOINT.display)
        bad = FrameRef(SCOPE, 6, "bad", 1, 512, 768)
        good = FrameRef(SCOPE, 9, "ok", 2, 512, 768)
        with self.assertRaises(ValueError):
            await decoder(Video(bad, b"broken"))
        packet, = [v async for v in AvEncoder().video(feed((good, pattern())))]
        self.assertEqual((await decoder(packet)).seq, 9)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "requires real isolated Codex CLI")
    async def test_video_speech_and_action_receipts_through_cli(self):
        class Speech:
            async def recognize(self, samples):
                async for sample in samples:
                    if sample.seq == 1 and len(sample.data) == 640 and any(sample.data):
                        yield words(1, "new input")
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with resident(model, "stream") as (target, connector, gate), asyncio.timeout(30):
                    rig = Rig(encoder=AvEncoder())
                    # This fixture feeds just two audio blocks. Capture-idle notices
                    # can arrive before CLI reconciliation on the same control link.
                    def action_reports():
                        return [r for r in rig.link.reports if not isinstance(r, AudioBoundary)]

                    offer = desktop_offer(GRANT, (BOUNDS,), OPTIONS, voice_receipts=True)
                    endpoint = Endpoint.from_offer(offer, scale="1/2")
                    peer = Receiver(GRANT, rig.link.peer, endpoint.display)
                    settings = Settings(model, Cadence(10))
                    async with open_live(GRANT, settings, endpoint, foreground=target,
                                         background=None, decode=peer.decode, cli=cli,
                                         connector=connector) as live:
                        await rig.start()
                        try:
                            async with asyncio.TaskGroup() as jobs:
                                job = jobs.create_task(live.serve(peer, DecodedPCM(Speech())))
                                rig.source.post(10, pattern())
                                # The resident fixture emits ordinary text as its readiness signal.
                                # It must reach the turn history without going to the device.
                                await wait_for(lambda: live.harness.state is not None and
                                               live.harness.state.output.get(0))
                                self.assertEqual("".join(live.harness.state.output[0]), "ready")
                                self.assertTrue(rig.overlays.queue.empty())
                                for seq in (1, 2):
                                    rig.source.sound.send((rig.session.clock() + seq * 20_000_000,
                                                           PcmBlock(b"\x01\x10" * 960, seq)))
                                await wait_for(lambda: bool(live.harness.inbox.speech))
                                rig.source.post(11, pattern())
                                await wait_for(lambda: len(rig.device.events) >= 2 and action_reports())
                                self.assertEqual([i.status for i in action_reports()],
                                                 ["completed"], rig.link.reports)
                                self.assertEqual(rig.device.events,
                                                 [("move", -491, 41), ("text", "你")])
                                self.assertFalse(live.harness.turn.closed)
                                gate.write(b"finish\n")
                                await gate.drain()
                                await wait_for(lambda: len(action_reports()) >= 2 and live.harness.results)
                                self.assertEqual(rig.device.events,
                                                 [("move", -491, 41), ("text", "你"), ("text", "好")])
                                ack = await rig.acks.get()
                                self.assertEqual((ack.frame_seq, ack.early), (11, model is Model.QWEN))
                                self.assertEqual([x.status for x in action_reports()], ["completed"] * 2)
                                await wait_for(lambda: not live.harness.actions.pending)
                                await rig.end()
                                await job
                        finally:
                            await rig.end()
                        self.assertEqual(peer.audio_errors, 0)
