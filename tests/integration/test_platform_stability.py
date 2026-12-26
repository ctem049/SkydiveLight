"""Bounded queues, native lifecycle and timing. No real devices or RTC libraries."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.input import InputExecutor, InputLimits
from client.input.contract import decode
from client.input.queue import InputQueue
from client.input.runner import receipt
from client.input.stream import fingerprint
from transport.link import VideoFeedback
from server.media.av import VideoDecoder
from shared.actions.identity import action_label, action_number
from shared.events import FollowingAction, Receipt, Video
from tests.server.fakes import frame_clock, GRANT, frame
from tests.windows_input import test_stream
from tests.windows_input.test_daily_recovery import edge
from tests.windows_input.test_stream import SCREEN, Slow, packet
from .test_platform_contract import BOUND, sample
from .test_timed_actions import commands, fragment
from .test_windows_session import Rig


class AuthorizedSlow(Slow):
    cleanup_failed = False

    def bind_submit(self, authorize):
        self.authorize = authorize

    def cleanup_up(self, key):
        self.up(key)


class Stability(unittest.IsolatedAsyncioTestCase):
    make, read = test_stream.Streams.make, test_stream.Streams.read
    until = test_stream.Streams.until

    def test_identifiers(self):
        for n in (1, 2, 10**19 - 1):
            self.assertEqual(action_number(action_label(n)), n)
        for label in ("legacy-id", None, 1, "op/0", "op/01", "op/1\n", "op/-2", "op/１", "op/" + "9"*20):
            with self.assertRaises(ValueError):
                action_number(label)

    async def test_invalid_number_and_retired_replay_are_never_injected(self):
        ex = self.make(recent_capacity=1)
        ex.submit(packet("01", text="x"))
        self.assertEqual((await anext(self.results)).status, "not_sent")
        for n in (1, 3):
            ex.submit(packet(n, text="a"))
            await self.read(n)
        for n in (1, 2, 3):
            ex.submit(packet(n, text="b"))
            await self.read(n, "unknown")
        self.assertEqual(self.device.events, [("text", "a")] * 2)

    async def test_consumer_stall_keeps_final_status_and_revokes_before_more_input(self):
        ex = self.make(receipt_backlog=2, report_progress=True)
        for n in (1, 2):
            ex.submit(packet(n, text="a"))
            await self.until(lambda: ex._pending_terminal == n)
        self.assertLessEqual(ex._pending_reports, 4)
        with self.assertRaises(BufferError):
            ex.submit(packet(3, text="b"))
        self.assertTrue(ex._gate.closed)
        await ex.aclose()
        finals = [r async for r in self.results if isinstance(r, Receipt)]
        self.assertEqual([r.status for r in finals], ["completed"] * 2)
        self.assertEqual(self.device.events, [("text", "a")] * 2)
        self.assertEqual(ex._pending_reports, 0)

    def test_terminal_receipt_owned_by_exact_admission_only(self):
        queue = InputQueue(InputLimits())
        _, options, _ = sample("linux")
        action = packet(1, text="xy")
        work, reason = queue.enqueue(action, fingerprint(action), BOUND, 1,
                                     decode(action, BOUND, options), 2, now=1, presses={})
        self.assertIsNone(reason)
        self.assertIs(queue.waiting.popleft(), work)
        # Neither another job carrying the same ID nor a late callback may retire it twice.
        done = receipt(action, "completed", total=1, confirmed=1)
        self.assertFalse(queue.retire(replace(work), done))
        self.assertEqual(queue.pending_bytes, 2)
        self.assertTrue(queue.retire(work, done))
        self.assertFalse(queue.retire(work, replace(done, status="unknown")))
        self.assertFalse(work.chain.failed)
        self.assertEqual((queue.pending_bytes, queue.history.size), (0, 1))
        self.assertEqual(queue.history.retired(action, fingerprint(action)), done)

    def test_idle_typing_retains_only_original_release_and_bounds_history(self):
        q = InputQueue(InputLimits(timeout_capacity=1))
        _, opts, desk = sample("linux")
        presses = {"a": object()}

        def admit(action):
            return q.enqueue(action, fingerprint(action), BOUND, 0, decode(action, BOUND, opts),
                             0, now=1, presses=presses)

        first = packet(1, "begin", text="a")
        typing, reason = admit(first)
        self.assertIsNone(reason)
        self.assertIs(q.waiting.popleft(), typing)
        action, = commands(desk, fragment("release()", "clear"))
        action = replace(action, action_id="op/2", basis=first.basis)
        release, reason = admit(action)
        self.assertIsNone(reason)
        self.assertFalse(release.reserved)
        presses["b"] = object()
        self.assertFalse(q.timeout(typing, presses))
        self.assertTrue(release.scoped_release)
        self.assertEqual(set(release.releases), {"a"})
        del q.active[first.action_id]
        self.assertIn("timed out", admit(packet(3, text="x"))[1])
        new = replace(first, action_id="op/4", basis=replace(first.basis, request_id="new"))
        self.assertIn("history full", admit(new)[1])
        self.assertEqual(len(q.timed_out), 1)

    async def test_timer_disposal_fault_does_not_strand_a_key_or_receipt_consumer(self):
        _, opts, _ = sample("linux")
        device, timer = Slow(), Mock()
        timer.close.side_effect = RuntimeError("private driver message")
        ex = InputExecutor(GRANT, device, clock=frame_clock(), options=opts, timer=timer)
        self.device, self.results = device, ex.receipts()
        ex.bind(frame(10), SCREEN)
        ex.submit(edge(1, "a", down=True))
        try:
            await self.read(1)
        finally:
            with self.assertRaisesRegex(RuntimeError, "^input timer cleanup failed$"):
                await ex.aclose()
        self.assertFalse(ex.held)
        self.assertEqual(device.events, [("down", "a"), ("up", "a")])
        self.assertIsNone(await asyncio.wait_for(anext(self.results, None), 1))
        timer.close.assert_called_once()

    async def test_timeout_cleanup_after_failed_sibling_releases_owned_hold(self):
        _, opts, desk = sample("linux")
        device = Slow()
        ex = InputExecutor(GRANT, device, clock=frame_clock(), options=opts)
        self.addAsyncCleanup(ex.aclose)
        self.addCleanup(device.resume.set)
        self.device, self.results = device, ex.receipts()
        ex.bind(frame(10), SCREEN)
        ex.submit(edge(1, "a", down=True))
        await self.read(1)
        start = packet(2, "begin", text="x")
        clear, = commands(desk, fragment("release()", "clear"))
        with patch("client.input.executor.STREAM_IDLE_NS", 30_000_000):
            ex.submit(start)
            self.assertTrue(await asyncio.to_thread(device.entered.wait, 1))
            ex.submit(FollowingAction("op/3", 0, start.basis, clear.name, clear.arguments_json,
                                      after=start.action_id, same_clock=False))
            device.resume.set()
            await self.read(2, "partial")
            await self.read(3)
        self.assertFalse(ex.held)
        self.assertEqual(device.events, [("down", "a"), ("text", "x"), ("up", "a")])

    async def test_stalled_native_input_blocks_same_domain_only_until_actual_exit(self):
        device = AuthorizedSlow()
        ex = InputExecutor.native(GRANT, device, input_domain="fixture", clock=frame_clock(), shutdown_ms=15)
        self.addAsyncCleanup(ex.aclose)
        self.addCleanup(device.resume.set)
        ex.bind(frame(10), SCREEN)
        ex.submit(packet(1, text="a"))
        self.assertTrue(await asyncio.to_thread(device.entered.wait, 1))
        with self.assertRaises(TimeoutError):
            await ex.aclose()
        self.assertTrue(ex.cleanup_failed)
        with self.assertRaises(PermissionError):
            InputExecutor.native(GRANT, AuthorizedSlow(), input_domain="fixture")
        await InputExecutor.native(GRANT, AuthorizedSlow(), input_domain="another").aclose()
        device.resume.set()
        await self.until(lambda: not ex._thread.is_alive())
        await InputExecutor.native(GRANT, AuthorizedSlow(), input_domain="fixture").aclose()

    async def test_track_state_converges_per_source(self):
        rig = Rig()
        self.addAsyncCleanup(rig.session.aclose, rig.link)
        states = rig.session.tracks.status
        for source, state in (("audio", "starting"), ("audio", "starting"),
                              ("video", "starting"), ("audio", "live"), ("audio", "live")):
            rig.session.tracks._media(source, state)
        self.assertEqual((states["audio"], states["video"]), ("live", "starting"))

    async def test_cancelled_closer_still_drains_once_and_concurrent_close_joins(self):
        rig = Rig()
        real_close = rig.executor.aclose
        self.addAsyncCleanup(real_close)
        entered, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def drain():
            entered.set()
            await resume.wait()
            await real_close()
            finished.set()

        rig.executor.aclose = AsyncMock(side_effect=drain)
        first = asyncio.create_task(rig.session.aclose(rig.link))
        await asyncio.wait_for(entered.wait(), 2)
        second = asyncio.create_task(rig.session.aclose())
        try:
            await asyncio.sleep(0)
            first.cancel()
            await asyncio.sleep(0)
            waiting = not second.done()
        finally:
            resume.set()
            results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 2)
        self.assertTrue(waiting and finished.is_set())
        self.assertTrue(rig.session.authority.revoked and rig.link.closed)
        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertIsNone(results[1])
        rig.executor.aclose.assert_awaited_once()

    async def test_network_failure_survives_two_stop_errors_without_leaking_details(self):
        rig = Rig()
        await rig.start()
        await self.until(lambda: rig.source.video_runs == 1)
        primary = rig.link.error = TimeoutError("peer detail")
        original = rig.executor.stop

        def fail_once(event):
            original(event)
            if stop.call_count == 1:
                raise OSError("input detail")

        with patch.object(rig.executor, "stop", side_effect=fail_once) as stop, \
                patch.object(rig.source, "stop", side_effect=RuntimeError("capture detail")) as capture:
            rig.link.commands.send(None)
            with self.assertRaises(TimeoutError) as failure:
                await asyncio.wait_for(rig.job, 3)
        self.assertIs(failure.exception.__cause__, primary)
        self.assertIn("input stop also failed: OSError", primary.__notes__)
        self.assertIn("capture stop also failed: RuntimeError", primary.__notes__)
        self.assertNotIn("detail", str(primary.__notes__))
        self.assertTrue(stop.called and capture.called and rig.link.closed)

    async def test_failed_close_does_not_cancel_input_cleanup(self):
        rig = Rig()
        finished = asyncio.Event()
        close = rig.executor.aclose

        async def drain():
            await asyncio.sleep(.02)
            await close()
            finished.set()

        rig.executor.aclose = drain
        rig.link.close = AsyncMock(side_effect=ConnectionError("fixture"))
        with self.assertRaises(ExceptionGroup):
            await rig.session.aclose(rig.link)
        self.assertTrue(finished.is_set())
        self.assertTrue(rig.session.authority.revoked)

    async def test_codec_projects_a_decoded_frame(self):
        feedback = VideoFeedback(3, 1, 0, 0, 57)
        self.assertFalse(hasattr(feedback, "decode_ns"))
        decoder = VideoDecoder(GRANT, SimpleNamespace(bounds=(0, 0, 512, 768)))
        decoder._codec = Mock()
        decoder._codec.decode.return_value = [SimpleNamespace(pts=10, is_corrupt=False)]
        fake_av = SimpleNamespace(Packet=lambda _: SimpleNamespace())
        with patch.dict("sys.modules", av=fake_av), patch("server.media.av.project") as project:
            await decoder(Video(frame(10), b"fixture"))
            project.assert_called_once()
            self.assertEqual(project.call_args.args[1].seq, 10)
