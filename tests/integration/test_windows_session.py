"""Test the Windows grant boundary with synthetic media and a recording device."""
import asyncio
from dataclasses import replace
from time import perf_counter_ns
import unittest
from threading import Event

from client.input import InputExecutor, InputOptions
from client.platform import Desktop
from client.session.live import LiveSession
from client.session.options import SessionCallbacks, SessionPolicy
from client.session.offer import desktop_offer
from deployment.live import Endpoint
from shared.protocol.failures import error_tag
from shared.events import Action, Audio, Basis, Control, FrameRef, MediaStatus, Overlay, Video
from tests.integration.test_deployment import assemble
from tests.server.fakes import GRANT, SCOPE, Peer, Pipe
from tests.server.test_live import until
from tests.windows_input.fakes import Device

BOUNDS = (-512, 0, 0, 768)
OPTIONS = InputOptions(timeline=False, type_paste=False, game_mode=False)


class Source:
    def __init__(self, scope=SCOPE):
        self.scope = scope
        self.picture, self.sound = Pipe(), Pipe()
        self.closed = False
        self.video_runs = self.audio_runs = 0
        self.bounds = BOUNDS
        self.seen = {}

    def post(self, seq, pixels=b"encoded"):
        x, y, right, bottom = self.bounds
        ref = FrameRef(self.scope, seq, f"capture-{seq}", perf_counter_ns(), right-x, bottom-y)
        self.picture.send((ref, pixels))
        return ref

    async def frames(self, grant):
        self.video_runs += 1
        async for ref, raw in self.picture():
            self.seen[ref] = self.bounds
            yield ref, raw

    async def samples(self, grant):
        self.audio_runs += 1
        async for block in self.sound():
            yield block

    def rect_for(self, frame):
        return self.seen.get(frame)

    def minimized(self):
        return False

    def stop_audio(self):
        self.sound.send(None)

    def stop(self):
        self.closed = True
        self.picture.send(None)
        self.stop_audio()


class Passthrough:
    async def video(self, frames, *, feedback=None, status=None):
        async for ref, data in frames:
            yield Video(ref, data)

    async def audio(self, scope, samples):
        seq = 0
        async for stamp, data in samples:
            seq += 1
            yield Audio(scope, seq, stamp, 20_000_000, data)


class Switch:
    def __init__(self, callback):
        self.emit = callback
        self.ready = self.closed = False

    def start(self):
        self.ready = True

    def stop(self):
        self.ready = False

    def close(self):
        self.closed = True


class Connection:
    """Bidirectional channels. Neither production adapter depends on this fixture."""

    def __init__(self):
        self.peer = Peer()
        self.reports = []
        self.closed = False
        self.commands = self.peer.commands

    async def report(self, item):
        self.reports.append(item)
        self.peer.events.send(item)

    async def send_audio(self, item):
        self.peer.audio.send(item)

    async def send_video(self, item):
        self.peer.video.send(item)

    async def close(self):
        self.closed = True
        self.peer.events.send(None)


class Rig:
    def __init__(self, grant=GRANT, *, controls=Switch, encoder=None, progress=False,
                 status=None, wait_for_asr=False, capture=None, bounds=BOUNDS, options=OPTIONS,
                 device=None, observe=None, prepare=None, manual_priority=False, **session_options):
        self.source = capture if capture is not None else Source(grant.scope)
        self.link = Connection()
        self.device = Device() if device is None else device
        self.executor = InputExecutor(grant, self.device, options=options, report_progress=progress,
                                      observe=observe, manual_priority=manual_priority)
        self.overlays, self.acks = Pipe(), Pipe()
        desktop = Desktop(self.source, encoder or Passthrough(), self.executor, controls,
                          minimized=lambda: self.source.minimized(), prepare=prepare)

        async def connect(actual):
            if grant != actual:
                raise PermissionError
            return self.link
        callbacks = SessionCallbacks(show=self._post(self.overlays), speech_ack=self._post(self.acks),
                                     status=status)
        self.session = LiveSession(grant, desktop, (bounds,), opener=connect, callbacks=callbacks,
                                   wait_for_asr=wait_for_asr, policy=SessionPolicy(**session_options))
        self.grant = grant
        self.ids = {}

    def _post(self, pipe):
        return lambda event: self.loop.call_soon_threadsafe(pipe.send, event)

    def action(self, ref, label, name="mousemove", args='{"x":10,"y":30}', gen=0):
        number = self.ids.setdefault(label, len(self.ids) + 1)
        self.link.commands.send(Action(f"op/{number}", gen, Basis("request", 0, ref), name, args))

    async def start(self):
        self.loop = asyncio.get_running_loop()
        link = await self.session.connect(self.grant)
        self.job = asyncio.create_task(self.session.run(self.grant, link))
        await until(lambda: self.session.controls.ready)

    async def end(self):
        self.session.revoke()
        await asyncio.wait_for(self.job, 3)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_video_setup_is_not_a_voluntary_stop(self):
        async def broken():
            raise RuntimeError("private codec error")

        updates = []
        rig = Rig(prepare=broken, status=lambda **fields: updates.append(fields))
        link = await rig.session.connect(rig.grant)
        with self.assertRaises(ExceptionGroup):
            await asyncio.wait_for(rig.session.run(rig.grant, link), 2)
        self.assertEqual(rig.session.status["end_reason"], "video")
        self.assertEqual(updates[-1], {"end_reason": "video"})
        self.assertTrue(rig.link.closed and rig.source.closed)

    async def test_prepare_cleanup_does_not_wait_for_a_frame_or_stuck_driver(self):
        for lost in (True, False):
            rig = Rig(connect_timeout=1 if lost else .15)
            entered, released = asyncio.Event(), asyncio.Event()

            async def prepare():
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    released.set()

            rig.session.desktop = replace(rig.session.desktop, prepare=prepare)
            async with asyncio.timeout(2):
                await rig.start()
                await entered.wait()
                await until(lambda: rig.source.audio_runs == 1)
                if lost:
                    rig.link.commands.send(None)
                    await rig.job
                else:
                    with self.assertRaisesRegex(TimeoutError, "session interrupted"):
                        await rig.job
            self.assertTrue(released.is_set() and rig.link.closed and rig.source.closed)
            self.assertEqual((rig.source.video_runs, rig.source.audio_runs), (0, 1))

    async def test_voice_waits_for_recognizer_but_not_for_video_warmup(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def prepare():
            entered.set()
            await release.wait()

        rig = Rig(prepare=prepare, wait_for_asr=True)
        await rig.start()
        try:
            async with asyncio.timeout(2):
                await entered.wait()
                await until(lambda: rig.session.status.get("audio") == "starting")
                self.assertEqual((rig.source.video_runs, rig.source.audio_runs), (0, 0))
                rig.link.commands.send(MediaStatus(SCOPE, "asr", "ready", 0))
                await until(lambda: rig.source.audio_runs == 1)
                rig.source.sound.send((perf_counter_ns(), b"first"))
                self.assertEqual((await rig.link.peer.audio.get()).seq, 1)
                self.assertEqual(rig.source.video_runs, 0)
                release.set()
                rig.source.post(1)
                self.assertEqual((await rig.link.peer.video.get()).frame.seq, 1)
                self.assertEqual(rig.source.audio_runs, 1)
        finally:
            await rig.end()

    async def test_tail_timeout_visible_only_for_same_mute(self):
        updates = []
        r = Rig(progress=True, status=lambda **changes: updates.append(changes))
        await r.start()
        self.addAsyncCleanup(r.end)
        r.session.local("toggle_audio")
        await until(lambda: r.session.status.get("audio") == "off")
        r.link.commands.send(MediaStatus(SCOPE, "asr", "incomplete", 1))
        await until(lambda: any(u.get("voice_notice") == "incomplete" for u in updates))
        r.session.local("toggle_audio")
        r.link.commands.send(MediaStatus(SCOPE, "asr", "incomplete", 1),
                             MediaStatus(SCOPE, "asr", "final", 2))
        await until(lambda: any(u.get("voice_notice") == "final" for u in updates))
        self.assertEqual(sum(u.get("voice_notice") == "incomplete" for u in updates), 1)

    async def test_voice_notices_and_completed_action_counts(self):
        updates = []
        r = Rig(progress=True, status=lambda **changes: updates.append(changes))
        await r.start()
        self.addAsyncCleanup(r.end)
        old = r.source.post(1)
        await r.link.peer.video.get()
        r.link.commands.send(MediaStatus(SCOPE, "asr", "saved", 23),
                             MediaStatus(SCOPE, "asr", "incomplete", 0))
        r.action(old, "only")
        r.action(old, "only")
        r.action(replace(old, capture_id="fake"), "bad")
        await until(lambda: sum(hasattr(item, "status") for item in r.link.reports) == 2)
        self.assertEqual([u["voice_notice"] for u in updates if "voice_notice" in u], ["incomplete"])
        self.assertEqual([u["completed"] for u in updates if "completed" in u], [1])

    async def start(self, grant=GRANT, **options):
        rig = Rig(grant, **options)
        await rig.start()
        self.addAsyncCleanup(rig.end)
        return rig

    async def test_dispatch_is_bound_to_the_sent_frame_not_latest(self):
        r = await self.start()
        old = r.source.post(1)
        new = r.source.post(2)
        peer = r.link.peer
        self.assertEqual((await peer.video.get()).frame, old)
        self.assertEqual((await peer.video.get()).frame, new)
        r.action(old, "first")
        r.action(old, "first")
        r.action(replace(new, capture_id="fake"), "unknown")
        await until(lambda: len({i.action_id for i in r.link.reports}) == 2)
        self.assertEqual({i.action_id: i.status for i in r.link.reports},
                         {"op/1": "completed", "op/2": "not_sent"})
        self.assertEqual(r.device.events, [("move", -502, 30)])

    async def test_blocked_media_cannot_hold_the_keyboard_or_delay_revoke(self):
        r = await self.start()
        ref = r.source.post(1)
        await r.link.peer.video.get()
        blocked = set()

        async def stall(frame):
            blocked.add(type(frame))
            await asyncio.Event().wait()
        r.link.send_video = r.link.send_audio = stall
        r.source.post(2)
        r.source.sound.send((perf_counter_ns(), b"block"))
        await until(lambda: blocked == {Video, Audio})
        r.action(ref, "down", "keydown", '{"chords":[["Left"]]}')
        result = await r.link.peer.events.get()
        self.assertEqual(result.status, "completed")
        self.assertEqual(r.device.events, [("down", "Left")])
        await asyncio.to_thread(r.session.controls.emit, "revoke")
        await asyncio.wait_for(r.job, 3)
        self.assertTrue(r.source.closed and r.link.closed and r.session.controls.closed)
        self.assertEqual(r.device.events[-1], ("up", "Left"))
        self.assertFalse(r.executor.held or r.executor.cleanup_failed)

    async def test_only_local_resume_and_a_new_capture_can_reauthorize_input(self):
        r = await self.start()
        ref = r.source.post(1)
        await r.link.peer.video.get()
        r.session.pause_input()
        self.assertEqual((await r.link.peer.events.get()).kind, "pause")
        r.link.commands.send(Control(SCOPE, 2, "resume"))
        r.action(ref, "blocked", gen=2)
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        r.session.local("resume")
        self.assertEqual((await r.link.peer.events.get()).generation, 2)
        r.action(ref, "old", gen=2)
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        ref = r.source.post(2)
        await r.link.peer.video.get()
        r.action(ref, "new", gen=2)
        self.assertEqual((await r.link.peer.events.get()).status, "completed")

    async def test_audio_toggle_preserves_source_timeline_and_video(self):
        r = await self.start()
        now = perf_counter_ns()
        r.session.clock = lambda: now
        r.source.sound.send((now, b"first"))
        self.assertEqual((await r.link.peer.audio.get()).seq, 1)
        r.session.local("toggle_audio")
        await until(lambda: r.session.status.get("audio") == "off")
        r.source.post(1)
        self.assertEqual((await r.link.peer.video.get()).frame.seq, 1)
        r.session.local("toggle_audio")
        await until(lambda: r.source.audio_runs == 2)
        now += 200_000_000
        r.source.sound.send((now, b"second"))
        self.assertEqual((await r.link.peer.audio.get()).seq, 11)
        self.assertEqual(r.source.video_runs, 1)

    async def test_muting_cancels_downstream_audio_send_only(self):
        r = await self.start()
        started, finished = asyncio.Event(), asyncio.Event()

        async def stall(block):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()

        r.link.send_audio = stall
        r.source.sound.send((perf_counter_ns(), b"fresh"))
        await asyncio.wait_for(started.wait(), 2)
        r.session.local("toggle_audio")
        await asyncio.wait_for(finished.wait(), 2)
        r.source.post(1)
        await r.link.peer.video.get()
        self.assertFalse(r.job.done())

    async def test_expired_audio_is_not_sent_and_leaves_a_sequence_gap(self):
        r = await self.start()
        r.session.clock = lambda: 1_000_000_000
        r.source.sound.send((839_999_999, b"expired"), (840_000_000, b"ok"))
        sent = await r.link.peer.audio.get()
        self.assertEqual((sent.seq, sent.data, r.session.expired_audio), (2, b"ok", 1))

    async def test_video_loss_blocks_new_input_but_not_recognition(self):
        r = await self.start()
        ref = r.source.post(1)
        await r.link.peer.video.get()
        r.source.picture.send(None)
        self.assertEqual((await r.link.peer.events.get()).kind, "pause")
        r.session.local("resume")
        r.action(ref, "not live", gen=1)
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        r.source.sound.send((perf_counter_ns(), b"next"))
        self.assertEqual((await r.link.peer.audio.get()).data, b"next")

    def test_capabilities_are_bound_to_authorized_endpoint(self):
        for paste in (False, True):
            options = replace(OPTIONS, type_paste=paste)
            offer = desktop_offer(GRANT, (BOUNDS,), options, manual_priority=False)
            endpoint = Endpoint.from_offer(offer, scale="1/2")
            live = assemble(endpoint=endpoint)
            self.assertEqual(live.harness.actions.options.type_paste, paste)
            self.assertFalse(live.harness.actions.manual_priority)
            self.assertTrue(live.harness.actions.options.mouse_holds)
            with self.assertRaises(ValueError):
                assemble(endpoint=endpoint, grant=replace(GRANT, input=False))
            with self.assertRaises(ValueError):
                assemble(endpoint=replace(endpoint, actions=replace(endpoint.actions,
                                                                    type_paste=not paste)))
        with self.assertRaises(ValueError):
            replace(offer, timed_keys=False)

    async def test_audio_only_grant_never_asks_for_a_capture_target(self):
        grant = replace(GRANT, video=False, overlay=False, input=False)
        offer = desktop_offer(grant, (), OPTIONS)
        endpoint = Endpoint.from_offer(offer, scale="1/1")
        live = assemble(endpoint=endpoint, grant=grant)
        self.assertIsNone(live.observer.display)
        self.assertNotIn("exec_command", str(live.harness.tools))
        r = await self.start(grant)
        r.source.sound.send((perf_counter_ns(), b"audio"))
        self.assertEqual((await r.link.peer.audio.get()).data, b"audio")
        self.assertEqual(r.source.video_runs, 0)

    async def test_disabled_channels_cannot_be_enabled_by_peer_or_hotkey(self):
        r = await self.start(replace(GRANT, audio=False, input=False, overlay=False))
        r.session.local("toggle_audio")
        ref = r.source.post(1)
        await r.link.peer.video.get()
        r.action(ref, "no input")
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        self.assertEqual(r.source.audio_runs, 0)
        self.assertFalse(r.device.events)

    async def test_initial_function_key_returns_control_only_for_new_frames(self):
        from client.platform.windows.controls._policy import Policy, QUIET_NS

        class Startup(Switch):
            elapsed = 0

            def start(self):
                self.policy = Policy(self.emit, True, lambda: self.elapsed)
                self.policy.prime(lambda k: k == 0x70)
                super().start()

        r = Rig(controls=Startup, manual_priority=True)
        await r.start()
        self.addAsyncCleanup(r.end)
        async with asyncio.timeout(3):
            events = r.link.peer.events
            self.assertEqual((await events.get()).kind, "manual")
            old = r.source.post(1)
            await r.link.peer.video.get()
            switch = r.session.controls
            switch.elapsed = QUIET_NS
            switch.policy.check(lambda k: k == 0x70, lambda: True)
            self.assertEqual((await events.get()).kind, "handoff")
            r.action(old, "stale")
            self.assertEqual((await events.get()).status, "not_sent")
            self.assertEqual(r.device.events, [])
            fresh = r.source.post(2)
            await r.link.peer.video.get()
            r.action(fresh, "current")
            self.assertEqual((await events.get()).status, "completed")
            self.assertEqual(r.device.events, [("move", BOUNDS[0] + 10, 30)])

    async def test_manual_handoff_and_disconnect(self):
        r = await self.start(manual_priority=True)
        r.source.post(1)
        await r.link.peer.video.get()
        r.session.local("manual")
        manual = await r.link.peer.events.get()
        self.assertEqual((manual.kind, manual.generation), ("manual", 0))
        old = r.source.post(2)
        await r.link.peer.video.get()
        r.session.local("handoff")
        self.assertEqual((await r.link.peer.events.get()).kind, "handoff")
        r.action(old, "during manual")
        self.assertEqual((await r.link.peer.events.get()).status, "not_sent")
        r.link.commands.send(None)
        await asyncio.wait_for(r.job, 2)
        self.assertTrue(r.source.closed and r.session.controls.closed)
        with self.assertRaises(PermissionError):
            await r.session.connect(GRANT)

    async def test_pause_during_handshake_cancels_before_capture(self):
        r = Rig()
        started = asyncio.Event()

        async def waiting(grant):
            self.assertTrue(r.session.controls.ready)
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return r.link  # the final handshake raced the cancellation

        r.session.opener = waiting
        task = asyncio.create_task(r.session.connect(GRANT))
        await asyncio.wait_for(started.wait(), 2)
        r.session.controls.emit("pause")
        with self.assertRaises(PermissionError) as raised:
            await asyncio.wait_for(task, 2)
        self.assertEqual(error_tag(raised.exception), "setup.paused")
        self.assertTrue(r.link.closed and r.session.controls.closed)
        self.assertEqual((r.source.video_runs, r.source.audio_runs), (0, 0))

    async def test_bound_early_stop_never_starts_handshake(self):
        r = Rig()
        r.session._bind = lambda stop: stop("revoke")
        with self.assertRaises(PermissionError) as raised:
            await r.session.connect(GRANT)
        self.assertEqual(error_tag(raised.exception), "setup.stopped")
        self.assertTrue(r.session.controls.closed)
        self.assertFalse(r.link.closed)  # never opened

    async def test_coalesce_display_without_losing_clear_or_caption_text(self):
        import json
        r = Rig()
        self.addAsyncCleanup(r.session.aclose)
        basis = Basis("r", 1, r.source.post(1))
        clear = Overlay(SCOPE, "c", "clear", "{}", basis)
        r.session._display(None, clear)
        for _ in range(80):
            for item in ("x", "y"):
                event = Overlay(SCOPE, "c", "caption", json.dumps(dict(source="content", text=item)), basis)
                r.session._display(None, event)
        (_, top), (_, last) = r.session._display_queue
        self.assertEqual(top, clear)
        self.assertEqual(json.loads(last.payload_json)["text"], "xy" * 80)

    async def test_slow_render_cannot_delay_commands_or_revoke(self):
        r = await self.start()
        entered, release = Event(), Event()
        r.session.show = lambda item: (entered.set(), release.wait(3))
        ref = r.source.post(1)
        await r.link.peer.video.get()
        try:
            r.link.commands.send(Overlay(SCOPE, "o", "caption", "{}", Basis("r", 0, ref)))
            await until(entered.is_set)
            r.action(ref, "first")
            self.assertEqual((await r.link.peer.events.get()).status, "completed")
            await asyncio.wait_for(r.end(), 1)
        finally:
            release.set()

    async def test_asr_readiness_and_paused_audio_have_independent_epochs(self):
        r = Rig(wait_for_asr=True)
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.post(1)
        await r.link.peer.video.get()
        self.assertEqual(r.source.audio_runs, 0)
        r.link.commands.send(MediaStatus(SCOPE, "asr", "ready", 0))
        await until(lambda: r.source.audio_runs == 1)
        old = perf_counter_ns()
        r.session.local("pause")
        self.assertEqual((await r.link.peer.events.get()).audio_epoch, 1)
        r.source.sound.send((old, b"stale"), (perf_counter_ns(), b"change"))
        block = await r.link.peer.audio.get()
        self.assertEqual((block.epoch, block.data), (1, b"change"))
        r.session.local("resume")
        self.assertEqual((await r.link.peer.events.get()).audio_epoch, 2)

    async def test_repeat_pause_rotates_period_without_granting_input(self):
        r = await self.start()
        r.source.post(1)
        await r.link.peer.video.get()  # F8 during opening intentionally revokes.
        for generation in (1, 2):
            r.session.local("pause")
            event = await r.link.peer.events.get()
            self.assertEqual((event.generation, event.audio_epoch, event.kind),
                             (generation, generation, "pause"))
            self.assertTrue(r.session.authority.paused)

    async def test_old_packets_do_not_reset_fresh_audio_watchdog(self):
        r = Rig(audio_start_timeout=.08, audio_retries=0)
        await r.start()
        self.addAsyncCleanup(r.end)
        r.source.sound.send((1, b"expired"))
        failed = await asyncio.wait_for(r.link.peer.events.get(), 2)
        self.assertEqual((failed.mode, failed.epoch), ("failed", 1))
        self.assertEqual(r.source.audio_runs, 1)
        self.assertFalse(r.job.done())

    async def test_only_a_healthy_run_restores_the_audio_retry_budget(self):
        r = Rig(retry_seconds=.01, audio_retries=1)
        await r.start()
        self.addAsyncCleanup(r.end)
        for run, packets in enumerate((0, 50, 49), 1):
            await until(lambda: r.source.audio_runs == run)
            for i in range(packets):
                r.source.sound.send((perf_counter_ns(), b"sound"))
                await asyncio.wait_for(r.link.peer.audio.get(), 1)
            r.source.sound.send(None)
        await until(lambda: not r.session.tracks.audio_on)
        self.assertEqual(r.source.audio_runs, 3)
        self.assertFalse(r.job.done())

    async def test_control_start_failure_never_opens_capture(self):
        class Broken(Switch):
            def start(self):
                raise OSError
        r = Rig(controls=Broken)
        with self.assertRaises(OSError):
            await r.session.run(GRANT, r.link)
        self.assertEqual((r.source.audio_runs, r.source.video_runs), (0, 0))
        self.assertTrue(r.source.closed and r.link.closed)

    async def test_grant_cannot_open_twice_or_return_a_late_connection(self):
        r = Rig()
        self.addAsyncCleanup(r.session.aclose)
        opened, release = asyncio.Event(), asyncio.Event()

        async def connect(grant):
            if opened.is_set():
                return r.link
            opened.set()
            await release.wait()
            return r.link

        r.session.opener = connect
        first = asyncio.create_task(r.session.connect(GRANT))
        await opened.wait()
        try:
            with self.assertRaises(PermissionError):
                await r.session.connect(GRANT)
        finally:
            r.session.revoke()
            release.set()
        with self.assertRaises(PermissionError):
            await first
        self.assertTrue(r.link.closed)

    async def test_network_cleanup_cannot_delay_stop_on_cancellation(self):
        r = Rig()
        entered, teardown, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def delay_cleanup(packet):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                teardown.set()
                await release.wait()

        r.link.send_video = delay_cleanup
        await r.start()
        try:
            r.source.post(1)
            await asyncio.wait_for(entered.wait(), 2)
            r.job.cancel()
            await asyncio.wait_for(teardown.wait(), 2)
            await until(lambda: r.source.closed)
            self.assertFalse(r.job.done())
        finally:
            release.set()
            await asyncio.gather(r.job, return_exceptions=True)
        self.assertTrue(r.link.closed and r.session.controls.closed)
