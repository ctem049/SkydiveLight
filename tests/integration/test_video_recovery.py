"""No live hardware or grant is needed to exercise a capture restart."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest import IsolatedAsyncioTestCase, skipUnless

from client.diagnostics import video_diagnostics
from client.platform import TransientCaptureError
from client.platform.windows.capture import BgraFrame, FullDesktop, WindowsCapture
from client.platform.windows.capture.device import _native_error
from shared.events import MediaStatus, VideoGap
from tests.integration.test_windows_session import Rig, SCOPE, until


class VideoRecovery(IsolatedAsyncioTestCase):
    async def test_only_sustained_confirmations_replenish_retry_budget(self):
        r = Rig(video_retries=1, retry_seconds=.001)
        clock = perf_counter_ns()
        r.session.clock = lambda: clock
        original = r.source.frames

        async def frames(grant):
            async for pair in original(grant):
                yield pair
                if pair[0].seq in (1, 6, 11, 13):
                    raise TransientCaptureError()

        r.source.frames = frames
        await r.start()
        self.addAsyncCleanup(r.end)
        for seq in range(1, 14):
            clock += 800_000_000
            r.source.post(seq)
            self.assertEqual((await r.link.peer.video.get()).frame.seq, seq)
            if seq in (1, 6, 11):
                await until(lambda: r.source.video_runs == {1: 2, 6: 3, 11: 4}[seq])
            elif seq != 13:
                r.link.commands.send(MediaStatus(SCOPE, "video", "ready", seq, seq))
                await until(lambda: r.link.commands.queue.empty())
        await until(lambda: r.session.tracks.video.ended)
        self.assertTrue(r.session.authority.paused)
        self.assertEqual((r.source.video_runs, r.source.audio_runs), (4, 1))

    async def test_sending_is_not_decoding_and_old_ack_cannot_resolve_a_gap(self):
        r = Rig()
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.post(1)
        await r.link.peer.video.get()
        self.assertEqual(r.session.status["video"], "sent")
        ready = MediaStatus(SCOPE, "video", "ready", 1, 1)
        r.link.commands.send(ready, VideoGap(SCOPE, 1), ready)
        await until(lambda: r.session.status["video"] == "stalled")
        r.source.post(2)
        await r.link.peer.video.get()
        self.assertEqual(r.session.status["video"], "stalled")
        r.link.commands.send(replace(ready, seq=2, frame_seq=2), VideoGap(SCOPE, 1))
        await until(lambda: r.session.status["video"] == "live")

    async def rig(self, error, *, failures=1, retries=2):
        rig = Rig(retry_seconds=.001, video_retries=retries)
        frames = rig.source.frames
        async def source(grant):
            async for pair in frames(grant):
                yield pair
                if rig.source.video_runs <= failures:
                    raise error
        rig.source.frames = source
        await rig.start()
        self.addAsyncCleanup(rig.end)
        rig.source.post(1)
        await rig.link.peer.video.get()
        self.assertEqual((await rig.link.peer.events.get()).kind, "pause")
        return rig

    async def test_fresh_decode_enables_local_resume_only(self):
        r = await self.rig(TransientCaptureError())
        ref = r.source.post(12)
        await r.link.peer.video.get()
        self.assertEqual((r.source.video_runs, r.source.audio_runs), (2, 1))
        ready = MediaStatus(SCOPE, "video", "ready", 12, 12)
        r.link.commands.send(replace(ready, frame_seq=None), replace(ready, frame_seq=1),
                             replace(ready, scope=replace(SCOPE, epoch=SCOPE.epoch+1)))
        r.action(ref, "blocked", gen=1)
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        r.session.local("resume")
        self.assertTrue(r.session.authority.paused)
        r.link.commands.send(ready)
        await until(lambda: r.session.status.get("video") == "live")
        self.assertTrue(r.session.authority.paused)
        r.session.local("resume")
        self.assertEqual((await r.link.peer.events.get()).kind, "resume")
        r.action(ref, "past", gen=2)
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        new = r.source.post(13)
        await r.link.peer.video.get()
        r.action(new, "fresh", gen=2)
        self.assertEqual((await r.link.peer.events.get()).status, "completed")

    async def test_fail_closed_on_target_change_disabled_or_exhausted(self):
        for failure, limit, expected in [(PermissionError(), 2, 1), (OSError(), 2, 1),
                                         (TransientCaptureError(), 0, 1),
                                         (TransientCaptureError(), 1, 2)]:
            r = await self.rig(failure, retries=limit, failures=10)
            if expected == 2:
                r.source.post(2)
                await r.link.peer.video.get()
            await until(lambda: r.session.status.get("video") == type(failure).__name__)
            r.link.commands.send(MediaStatus(SCOPE, "video", "ready", 2, 2))
            r.session.local("resume")
            self.assertTrue(r.session.authority.paused)
            self.assertEqual(r.source.video_runs, expected)
            await r.end()


class WindowsStreamEnd(IsolatedAsyncioTestCase):
    """Use the real worker, mailbox, capture owner and session with synthetic devices."""

    async def start(self, *outcomes, **options):
        bounds = (0, 0, 64, 64)
        self.opened = []
        self.audio_opens = 0

        def video(target, fps, stop, emit):
            self.opened.append(target)
            n = len(self.opened)
            outcome = outcomes[n-1] if n <= len(outcomes) else "stay"
            if isinstance(outcome, Exception):
                raise outcome
            if outcome != "empty":
                emit(1, perf_counter_ns(), BgraFrame(bytes(64 * 64 * 4), bounds))
            if outcome == "stay":
                stop.wait(5)

        def audio(stop, emit):
            self.audio_opens += 1
            stop.wait(5)

        self.video, self.audio = video, audio
        capture = WindowsCapture(FullDesktop(), device=self)
        self.addCleanup(lambda: self.assertTrue(capture.join()))
        self.addCleanup(capture.stop)
        r = Rig(capture=capture, bounds=bounds, retry_seconds=options.pop("retry_seconds", .005), **options)
        await r.start()
        self.addAsyncCleanup(r.end)
        return r

    async def test_last_frame_drained_then_same_target_reopens_and_needs_ack_and_resume(self):
        r = await self.start("tail")
        self.assertEqual((await r.link.peer.video.get()).frame.seq, 1)
        self.assertEqual((await r.link.peer.events.get()).kind, "pause")
        self.assertEqual((await r.link.peer.video.get()).frame.seq, 2)
        self.assertIs(self.opened[0], self.opened[1])
        self.assertEqual(self.audio_opens, 1)
        ready = MediaStatus(SCOPE, "video", "ready", 1, 1)
        r.link.commands.send(ready)
        await until(lambda: r.link.commands.queue.empty())
        r.session.local("resume")
        self.assertTrue(r.session.authority.paused)
        r.link.commands.send(replace(ready, seq=2, frame_seq=2))
        await until(lambda: r.session.status["video"] == "live")
        self.assertTrue(r.session.authority.paused)
        r.session.local("resume")
        self.assertEqual((await r.link.peer.events.get()).kind, "resume")

    async def test_empty_restarts_are_bounded(self):
        r = await self.start("empty", "empty", "empty")
        await until(lambda: r.session.tracks.video.ended)
        self.assertEqual(len(self.opened), 3)
        self.assertEqual(r.session.status["video"], "ended")
        self.assertTrue(r.session.authority.paused)
        self.assertFalse(r.job.done())

    @skipUnless(find_spec("av"), "PyAV required")
    async def test_first_packet_after_restart_decodes_in_a_fresh_decoder(self):
        import av
        from client.media.av import AvEncoder

        r = await self.start("tail", encoder=AvEncoder(video_codec="libx264"))
        for seq in (1, 2):
            packet = await r.link.peer.video.get()
            self.assertEqual(packet.frame.seq, seq)
            frame, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
            self.assertEqual((frame.width, frame.height), (64, 64))
        self.assertEqual((len(self.opened), self.audio_opens), (2, 1))

    async def test_diagnostics_have_only_counters_and_classification(self):
        with TemporaryDirectory() as folder:
            with video_diagnostics(Path(folder)):
                failure = _native_error("skydivelight_video", 0x800705B4 - 2**32)
                r = await self.start("tail", failure, PermissionError("private detail"))
                await until(lambda: r.session.tracks.video.ended)
            log = (Path(folder) / "video.log").read_text(encoding="utf-8")
        self.assertIn("retry retries=1 reason=UnexpectedVideoEnd", log)
        self.assertIn("retry retries=2 reason=TransientCaptureError hresult=0x800705b4", log)
        self.assertIn("stopped retries=2 reason=PermissionError", log)
        self.assertIn("last_seq=1 age_ms=", log)
        self.assertNotIn("private detail", log)
        self.assertNotIn("skydivelight_video", log)

    async def test_intentional_stop_never_starts_a_replacement(self):
        r = await self.start()
        await r.link.peer.video.get()
        r.session.revoke()
        await asyncio.wait_for(r.job, 2)
        self.assertEqual(len(self.opened), 1)
        self.assertFalse(r.session.tracks.video.ended)

    async def test_target_loss_during_reopen_does_not_retry(self):
        r = await self.start("empty", PermissionError("private detail"))
        await until(lambda: r.session.tracks.video.ended)
        self.assertEqual((len(self.opened), r.session.status["video"]), (2, "PermissionError"))
        self.assertTrue(r.session.authority.paused)

    async def test_disconnect_during_backoff_does_not_reopen(self):
        r = await self.start("empty", retry_seconds=.5)
        await until(lambda: r.session.status.get("video") == "recovering")
        r.link.commands.send(None)
        await asyncio.wait_for(r.job, 2)
        self.assertEqual(len(self.opened), 1)
