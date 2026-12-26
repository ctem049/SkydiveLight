"""In-memory client grant, fake capture and local-only controls. No media devices."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from time import perf_counter_ns
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import Mock, patch

from client.media import TransientEncodeError
from client.media.av import AvEncoder, PcmBlock
from client.platform.windows import session as win
from client.platform.windows.capture.device import _native_error
from shared.events import Audio, Control, MediaStatus
from tests.integration.test_windows_session import (
    BOUNDS, GRANT, OPTIONS, SCOPE, Connection, Passthrough, Rig, Source, Switch, until,
)
from tests.windows_input.fakes import Device


class Recovery(IsolatedAsyncioTestCase):
    async def test_minimize_releases_holds_and_needs_real_new_picture(self):
        r = Rig()
        hidden = False
        r.source.minimized = lambda: hidden
        await r.start()
        self.addAsyncCleanup(r.end)
        ref = r.source.post(1)
        await r.link.peer.video.get()
        r.action(ref, "down", "keydown", '{"chords":[["Left"]]}')
        self.assertEqual((await r.link.peer.events.get()).status, "completed")
        hidden = True
        await until(lambda: r.session.status["video"] == "minimized")
        await until(lambda: r.device.events[-1] == ("up", "Left"))
        r.link.commands.send(MediaStatus(SCOPE, "video", "ready", 1, 1))
        r.action(ref, "stale")
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        r.source.post(2)
        await until(lambda: r.source.picture.queue.empty())
        self.assertTrue(r.link.peer.video.queue.empty())
        r.source.sound.send((perf_counter_ns(), b"live"))
        self.assertEqual((await r.link.peer.audio.get()).data, b"live")
        hidden = False
        await until(lambda: r.session.status["video"] == "recovering")
        # Even a late frame buffered before minimization cannot be sent.
        r.source.picture.send((replace(ref, seq=3), b"old"))
        fresh = r.source.post(4)
        self.assertEqual((await r.link.peer.video.get()).frame, fresh)
        self.assertTrue(r.session.tracks.video.blocked)
        r.link.commands.send(MediaStatus(SCOPE, "video", "ready", 2, 4))
        await until(lambda: r.session.status["video"] == "live")
        self.assertFalse(r.session.tracks.video.blocked)
        self.assertEqual((r.source.video_runs, r.source.audio_runs), (1, 1))

    async def test_minimized_during_encoding_restarts_only_the_invalid_chain(self):
        started, release = asyncio.Event(), asyncio.Event()
        chains = []

        class Blocked(Passthrough):
            async def video(self, frames, **kwargs):
                chains.append([])
                async for packet in super().video(frames, **kwargs):
                    chains[-1].append(packet.frame.seq)
                    if packet.frame.seq == 2:
                        started.set()
                        await release.wait()
                    yield packet

        r = Rig(encoder=Blocked())
        hidden = False
        r.source.minimized = lambda: hidden
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.post(1)
        await r.link.peer.video.get()
        r.source.post(2)
        await asyncio.wait_for(started.wait(), 2)
        hidden = True
        await until(lambda: r.session.status["video"] == "minimized")
        hidden = False
        await until(lambda: r.session.status["video"] == "recovering")
        release.set()
        fresh = r.source.post(3)
        self.assertEqual((await r.link.peer.video.get()).frame, fresh)
        self.assertEqual(chains, [[1, 2], [3]])
        self.assertEqual(r.source.video_runs, 1)

    async def test_wgc_gdi_and_encoder_transients_recover_once(self):
        for error in (_native_error("skydivelight_video", 0x800705B4),
                      _native_error("skydivelight_desktop", 0x800700AA),
                      TransientEncodeError("delayed output")):
            with self.subTest(error=error):
                class Interrupted(Passthrough):
                    async def video(self, frames, **kwargs):
                        async for packet in super().video(frames, **kwargs):
                            if packet.frame.seq == 1:
                                raise error
                            yield packet

                r = Rig(encoder=Interrupted(), retry_seconds=.001)
                await r.start()
                self.addAsyncCleanup(r.end)
                r.source.post(1)
                self.assertEqual((await r.link.peer.events.get()).kind, "pause")
                ref = r.source.post(2)
                self.assertEqual((await r.link.peer.video.get()).frame, ref)
                r.link.commands.send(MediaStatus(SCOPE, "video", "ready", 1, 2))
                await until(lambda: not r.session.tracks.video.blocked)
                self.assertTrue(r.session.authority.paused)
                self.assertEqual((r.source.video_runs, r.source.audio_runs), (2, 1))
                await r.end()

    @skipUnless(find_spec("av"), "optional PyAV")
    async def test_opus_metadata_preserves_fault_and_separates_source_and_delivery_loss(self):
        from transport.media import Sender, Join, metadata
        from server.media.av import Receiver
        from server.runtime.audio import DecodedPCM
        from tests.server.fakes import Peer

        grant = replace(GRANT, video=False, input=False, overlay=False)
        r = Rig(grant, encoder=AvEncoder(video_codec="libx264"))
        r.session.clock = lambda: 120_000_000
        await r.start()
        self.addAsyncCleanup(r.end)
        sender, join = Sender("audio"), Join("audio", ttl=.35)
        peer = Peer()
        for seq in (1, 2, 4, 5, 6):
            block = PcmBlock(bytes(1920), seq, 1 if seq == 2 else 0)
            r.source.sound.send((seq * 20_000_000, block))
            packet = await r.link.peer.audio.get()
            tick, description = sender.describe(packet)
            join.feed(tick, 0., descriptor=metadata(description))
            if seq != 4:
                joined = join.feed(tick, 0., data=packet.data)
                self.assertEqual(joined, packet)
                peer.audio.send(joined)
        peer.audio.send(None)
        raw = Receiver(grant, peer, None).audio()
        chunks = [c async for c in DecodedPCM(Mock()).packets(raw)]
        self.assertEqual([p.seq for p in chunks], [1, 2, 3, 4, 5, 6])
        self.assertEqual([p.discontinuity for p in chunks], [0, 1, 0, 0, 0, 0])
        self.assertEqual([p.sent_index for p in chunks], [1, 2, 0, 0, 4, 5])

    async def test_meter_continuity_and_capture_vs_send_index(self):
        class Slots(Passthrough):
            async def audio(self, scope, samples):
                async for stamp, block in samples:
                    yield Audio(scope, block.seq, stamp, 20_000_000, b"opus",
                                discontinuity=block.discontinuity)

        updates = []
        r = Rig(encoder=Slots(), status=lambda **kw: updates.append(kw))
        now = 1_000_000_000
        r.session.clock = lambda: now
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.sound.send((now - 200_000_000, PcmBlock(bytes(1920), 1, 1)),
                            (now, PcmBlock(b"\x00\x40" * 960, 3, 2)),
                            (now + 20_000_000, PcmBlock(bytes(1920), 4, 4)),
                            (now + 100_000_000, PcmBlock(b"\x00\x80" * 960, 8)))
        packets = [await r.link.peer.audio.get() for _ in range(3)]
        self.assertEqual([(p.seq, p.sent_index, p.epoch, p.discontinuity) for p in packets],
                         [(3, 1, 0, 3), (4, 2, 0, 4), (8, 3, 0, 0)])
        self.assertEqual([u["level"] for u in updates if "level" in u], [50, 100])
        r.session.local("toggle_audio")
        await until(lambda: r.session.status["audio"] == "off")
        self.assertEqual([u["level"] for u in updates if "level" in u][-1], 0)
        r.session.local("toggle_audio")
        await until(lambda: r.source.audio_runs == 2)
        now += 500_000_000
        r.source.sound.send((now, PcmBlock(bytes(1920), 1)))
        packet = await r.link.peer.audio.get()
        self.assertEqual((packet.sent_index, packet.epoch, packet.discontinuity), (4, 2, 0))


class StopReason(IsolatedAsyncioTestCase):
    async def test_remote_eof_local_revoke_and_control_generation(self):
        for local in (True, False):
            updates = []
            r = Rig(status=lambda **kw: updates.append(kw))
            await r.start()
            self.addAsyncCleanup(r.end)
            await until(lambda: r.source.video_runs == 1)
            r.session.local("pause")
            event = await r.link.peer.events.get()
            update = next(u for u in updates if u.get("paused"))
            self.assertEqual((update["generation"], update["changed_ns"]),
                             (event.generation, event.changed_ns))
            if local:
                r.session.local("revoke")
                r.link.error = TimeoutError("teardown")
            r.link.commands.send(None)
            await asyncio.wait_for(r.job, 3)
            self.assertEqual([u["end_reason"] for u in updates if "end_reason" in u],
                             ["local" if local else "remote"])

    async def test_eof_preserves_error_after_shutdown(self):
        for error, expected, reason in ((BufferError(), BufferError, "queue"),
                                        (TimeoutError(), TimeoutError, "timeout"),
                                        (EOFError(), ConnectionError, "connection")):
            updates = []
            r = Rig(status=lambda **kw: updates.append(kw))
            await r.start()
            r.link.error = error
            r.link.commands.send(None)
            with self.assertRaises(expected) as raised:
                await asyncio.wait_for(r.job, 3)
            self.assertIs(raised.exception.__cause__, error)
            self.assertEqual(updates[-1], {"end_reason": reason})
            self.assertTrue(r.link.closed and r.source.closed and r.session.controls.closed)

    async def test_late_transport_failure_is_sampled_once_for_reason_and_cause(self):
        primary = TimeoutError("first notification")

        class LateFailure(Connection):
            reads = 0

            @property
            def error(self):
                if not self.closed:
                    return None
                self.reads += 1
                return primary if self.reads == 1 else BufferError("secondary")

        rig = Rig()
        rig.link = LateFailure()
        await rig.start()
        rig.link.commands.send(None)
        with self.assertRaises(TimeoutError) as raised:
            await asyncio.wait_for(rig.job, 3)
        self.assertIs(raised.exception.__cause__, primary)
        self.assertEqual(rig.session.status["end_reason"], "timeout")
        self.assertEqual(rig.link.reads, 1)

    async def test_late_disconnect_reason_during_remote_close(self):
        r = Rig()
        close = r.link.close

        async def late():
            await close()
            r.link.error = TimeoutError()

        r.link.close = late
        await r.start()
        r.link.commands.send(None)
        with self.assertRaises(TimeoutError) as raised:
            await asyncio.wait_for(r.job, 3)
        self.assertIs(raised.exception.__cause__, r.link.error)

    async def test_track_fault_preserves_sibling_without_replaying(self):
        calls = []

        async def fail(packet):
            calls.append(packet)
            raise RuntimeError("isolated track failure")

        r = Rig()
        r.link.send_video = fail
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.post(1)
        self.assertEqual((await r.link.peer.events.get()).kind, "pause")
        r.source.sound.send((perf_counter_ns(), b"still live"))
        self.assertEqual((await r.link.peer.audio.get()).data, b"still live")
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.source.video_runs, 1)
        await r.end()

        r = Rig(retry_seconds=.01)
        send = r.link.send_audio
        r.link.send_audio = fail
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.sound.send((perf_counter_ns(), b"fault"))
        self.assertEqual((await r.link.peer.events.get()).mode, "failed")
        r.source.post(1)
        self.assertEqual((await r.link.peer.video.get()).frame.seq, 1)
        await until(lambda: r.source.audio_runs == 2)
        r.link.send_audio = send
        r.source.sound.send((perf_counter_ns(), b"new"))
        fresh = await r.link.peer.audio.get()
        self.assertEqual((fresh.data, fresh.sent_index), (b"new", 2))
        self.assertGreater(fresh.epoch, calls[-1].epoch)
        self.assertEqual(len(calls), 2)

    async def test_first_transport_failure_terminates_without_resend(self):
        for kind, failure, reason in (("video", RuntimeError(), "video"),
                                      ("audio", RuntimeError(), "audio"),
                                      ("video", ConnectionError(), "connection"),
                                      ("video", BufferError(), "queue")):
            updates = []
            calls = []

            async def fail(packet):
                calls.append(packet)
                raise failure

            grant = GRANT
            if isinstance(failure, RuntimeError):
                grant = (replace(GRANT, audio=False) if kind == "video"
                         else replace(GRANT, video=False, overlay=False, input=False))
            r = Rig(grant, status=lambda **kw: updates.append(kw))
            setattr(r.link, "send_" + kind, fail)
            await r.start()
            if kind == "video":
                r.source.post(1)
            else:
                r.source.sound.send((perf_counter_ns(), b"audio"))
            expected = BufferError if isinstance(failure, BufferError) else ConnectionError
            with self.assertRaises(expected) as raised:
                await asyncio.wait_for(r.job, 3)
            self.assertIs(raised.exception.__cause__, failure)
            self.assertEqual(updates[-1], {"end_reason": reason})
            self.assertEqual(len(calls), 1)
            self.assertTrue(r.link.closed and r.source.closed)

    async def test_local_report_overflow_stops_before_network(self):
        r = Rig()
        await r.start()
        r.session._reports = asyncio.Queue(1)
        event = Control(SCOPE, 1, "pause")
        r.session._enqueue(event)
        r.session._enqueue(event)
        self.assertTrue(r.source.closed)
        with self.assertRaises(BufferError):
            await asyncio.wait_for(r.job, 3)


class Assembly(IsolatedAsyncioTestCase):
    async def test_keyboard_health_with_input_even_without_trace(self):
        for authorized in (False, True):
            source, link, device = Source(), Connection(), Device()
            source.join = Mock(return_value=True)
            device.observe_injected = Mock()
            device.bind_submit = Mock()
            device.cleanup_up = device.up
            device.cleanup_failed = False

            async def opener(offer):
                link.commands.send(None)
                return link

            with (patch.object(win, "WindowsCapture", return_value=source),
                  patch.object(win, "WindowsDevice", return_value=device) as factory,
                  patch.object(win, "current_rect", return_value=BOUNDS),
                  patch.object(win, "WindowsControls", side_effect=lambda emit, **kw: Switch(emit)) as controls):
                await win.run_windows(replace(GRANT, input=authorized), win.Window(99),
                                      opener=opener, options=OPTIONS, show=lambda _: None)
            self.assertIs(controls.call_args.kwargs.get("on_injected"),
                          device.observe_injected if authorized else None)
            refresh = controls.call_args.kwargs.get("refresh_keyboard")
            self.assertEqual(refresh is not None, authorized)
            self.assertIs(refresh, factory.call_args.kwargs["refresh_keyboard"])
            device.bind_submit.assert_called_once()
