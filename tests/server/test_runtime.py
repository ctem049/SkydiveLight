import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.memory.history import History
from server.observation import Region
from server.observation.live import Cadence, Latest, to_source
from server.runtime.live import LiveRuntime
from server.runtime.speech import SpeechPeriods
from shared.events import Action, AnnotationState, Audio, AudioBoundary, Control, Grant, Receipt, Scope

from tests.server.fakes import GRANT, SCOPE, MockEngine, Peer, mock_bridge, view, words
from tests.server.test_live import OPTIONS, until


async def decode(video):
    return view(video.frame.seq, video.frame.scope)


class ASR:
    async def recognize(self, audio):
        async for chunk in audio:
            yield words(chunk.seq, chunk.data.decode())


class PausedSpeechTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        class Script:
            async def recognize(self, source, *, status):
                async for packet in source:
                    kind = packet.data.decode()
                    if kind in ("listening", "incomplete"):
                        status(kind)
                    else:
                        yield words(1, "edited task", kind, uid=str(packet.seq))

        self.sent, self.notices = [], []
        harness = SimpleNamespace(grant=GRANT, ingest=self.sent.append, media={},
                                  paused=True, revoked=False)
        self.periods = SpeechPeriods(harness, Script(), notify=self.notices.append)
        self.periods.change(Control(SCOPE, 1, "pause", audio_epoch=1))
        self.periods.feed(Audio(SCOPE, 1, 1, 20_000_000, b"final", epoch=1))
        await until(lambda: self.periods.saved is not None)
        self.assertFalse(self.sent)
        self.assertEqual(self.notices[-1].speech_tail, "edited task")

    async def asyncTearDown(self):
        self.periods._stop()
        await asyncio.gather(*self.periods.tasks, return_exceptions=True)

    def resume(self):
        self.periods.harness.paused = False
        self.periods.change(Control(SCOPE, 3, "resume", audio_epoch=3))
        self.assertEqual(len(self.sent), 1)
        return self.sent[0]

    async def test_confirm_latest_final_only_on_resume(self):
        self.periods.feed(Audio(SCOPE, 2, 2, 20_000_000, b"final", epoch=1))
        await until(lambda: len(self.notices) == 2)
        item = self.resume()
        self.assertTrue(item.confirmed_edit)
        self.assertEqual([t.utterance_id for t in item.speech], ["2"])

    async def test_new_draft_clears_old_final(self):
        self.periods.feed(Audio(SCOPE, 2, 2, 20_000_000, b"draft", epoch=1))
        await until(lambda: len(self.notices) == 2)
        self.assertFalse(self.resume().speech)

    async def test_damaged_replacement_cannot_restore_old_final(self):
        self.periods.feed(Audio(SCOPE, 2, 2, 20_000_000, b"incomplete", epoch=1))
        await until(lambda: len(self.notices) == 2)
        self.assertFalse(self.resume().speech)

    async def test_repeat_pause_discards_saved_instruction(self):
        self.periods.change(Control(SCOPE, 2, "pause", audio_epoch=2))
        self.assertFalse(self.resume().speech)

    async def test_muting_does_not_drain_the_paused_recording(self):
        self.periods.change(AudioBoundary(SCOPE, 2, "muted", 2))
        self.periods.feed(Audio(SCOPE, 2, 2, 20_000_000, b"final", epoch=1))
        self.assertFalse(self.resume().speech)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def runtime(self, grant=GRANT, cadence=Cadence(2.5, True), engine=None, asr=None,
                *, decoder=decode, **runtime_options):
        engine = engine or MockEngine()
        peer = Peer()
        mem = History(grant.scope, engine, OPTIONS)
        actions = Desktop(grant.scope, protocol=Structured())
        harness = LiveHarness(grant, engine.capabilities, actions, mem, bridge_factory=mock_bridge)
        task = asyncio.create_task(LiveRuntime(cadence, **runtime_options).serve(
            grant, peer, harness=harness, observer=Latest(grant.scope, decoder),
            speech=asr or ASR()))
        self.addAsyncCleanup(self.stop, task, peer)
        return peer, engine, harness, task

    async def stop(self, task, peer):
        peer.events.send(None)
        await asyncio.wait_for(task, 2)
        self.assertTrue(peer.closed)

    async def test_canvas_changes_follow_observations_without_extra_turns(self):
        peer, engine, h, task = self.runtime(cadence=Cadence(50.5))
        peer.send_frame(10)
        turn = await engine.started.get()
        for seq, count, removed in ((11, 2, False), (12, 1, True), (13, 0, True)):
            peer.events.send(AnnotationState(SCOPE, count, removed))
            await until(lambda: h.actions.reports.visible_marks == count)
            self.assertTrue(turn.added.queue.empty())
            peer.send_frame(seq)
            prompt, _, _ = await turn.added.get()
            self.assertEqual("annotations disappeared" in prompt, removed)
            self.assertEqual("still visible" in prompt, count > 0)
            turn.settle()
        self.assertFalse(task.done())

    async def test_first_video_timeout_then_recovery_without_reconnecting(self):
        grant = replace(GRANT, audio=False)
        peer, engine, h, task = self.runtime(grant, media_reports=True, video_timeout=.1)
        missing = await peer.commands.get()
        self.assertEqual((missing.source, missing.status), ("video", "unavailable"))
        self.assertTrue(engine.started.queue.empty())
        peer.send_frame(5)
        ready = await peer.commands.get()
        self.assertEqual((ready.status, ready.frame_seq), ("ready", 5))
        await engine.started.get()
        self.assertFalse(task.done())

    async def test_negotiated_pair_survives_frame_decode_gap(self):
        async def decoder(packet):
            if packet.frame.seq == 11:
                raise ValueError("video gap")
            return view(packet.frame.seq)

        peer, engine, h, task = self.runtime(cadence=Cadence(50.5), decoder=decoder)
        peer.send_frame(10)
        turn = await engine.started.get()
        turn.emit(0)
        click = await peer.commands.get()
        peer.audio.send(Audio(SCOPE, 1, 0, 1, b"paired input"))
        await until(lambda: bool(h.inbox.speech))
        peer.send_frame(11)
        await until(lambda: not h.video_live)
        self.assertTrue(turn.added.queue.empty())
        self.assertIn(click.action_id, h.actions.pending)
        self.assertFalse(task.done())
        peer.send_frame(12)
        text, image, update = await turn.added.get()
        self.assertIn("paired input", text)
        self.assertEqual((update.frame_seq, image.seq), (12, 12))
        self.assertEqual(turn.deadlines, [h.inbox.schedule.anchor + 2 * round(1e9 / 50.5)])
        self.assertEqual(h.generation, 0)
        turn.settle()
        peer.video.send(None)
        await until(lambda: h.media.get("video") == "eof")
        turn.end()
        await until(lambda: len(h.results) == 1)
        self.assertTrue(engine.started.queue.empty())
        self.assertFalse(task.done())

    async def test_live_channels_do_not_wait_for_receipt(self):
        peer, engine, h, task = self.runtime(cadence=Cadence(50.5))
        peer.send_frame(10)
        turn = await engine.started.get()
        turn.emit(0)
        click = await peer.commands.get()
        self.assertIsInstance(click, Action)
        peer.send_frame(11)
        feedback, image, _ = await turn.added.get()
        self.assertEqual(image.seq, 11)
        self.assertIn("click pending", feedback)
        turn.settle()
        peer.audio.send(Audio(SCOPE, 1, 0, 1, "停手".encode()))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(12)
        text, image, update = await turn.added.get()
        self.assertEqual(image.seq, 12)
        self.assertEqual(update.frame_seq, 12)
        self.assertIn("停手", text)
        self.assertIn(click.action_id, h.actions.pending)
        turn.settle()
        peer.events.send(Receipt(SCOPE, click.action_id, 0, "partial", None))
        await until(lambda: not h.actions.pending)
        self.assertFalse(task.done())
        peer.send_frame(13)
        text, image, _ = await turn.added.get()
        self.assertIn("click partial", text)
        peer.events.send(Control(SCOPE, 1, "revoke"))
        await asyncio.wait_for(task, 2)
        self.assertTrue(peer.closed and turn.cancelled)

    async def test_early_wakes_long_timer_and_coalesces_latest(self):
        peer, engine, h, _ = self.runtime(cadence=Cadence(0.05, True))
        peer.send_frame(10)
        turn = await engine.started.get()
        peer.send_frame(11)
        peer.send_frame(12)
        await until(lambda: peer.video.queue.empty())
        self.assertTrue(turn.added.queue.empty())
        turn.end()
        second = await engine.started.get()
        self.assertIs(second.session, turn.session)
        self.assertEqual(second.seq, 12)
        second.end()
        await until(lambda: len(h.results) == 2)
        peer.send_frame(12)
        await until(lambda: peer.video.queue.empty())
        self.assertTrue(engine.started.queue.empty())

    async def test_pause_is_not_a_new_model_request_until_resume(self):
        peer, engine, h, _ = self.runtime()
        peer.events.send(Control(SCOPE, 1, "pause"))
        await until(lambda: h.paused)
        peer.send_frame(10)
        await until(lambda: h.inbox.high == 10)
        self.assertTrue(engine.started.queue.empty())
        peer.events.send(Control(SCOPE, 2, "resume", changed_ns=11))
        await until(lambda: not h.paused)
        peer.send_frame(11)
        self.assertTrue(engine.started.queue.empty())
        peer.send_frame(12)
        await asyncio.wait_for(engine.started.get(), 2)

    async def test_pause_and_resume_reject_stale_controls(self):
        peer, engine, h, _ = self.runtime(cadence=Cadence(100))
        peer.send_frame(10)
        first = await engine.started.get()
        peer.events.send(Control(SCOPE, 2, "pause"), Control(SCOPE, 1, "resume"))
        await until(lambda: h.paused and peer.events.queue.empty())
        self.assertFalse(first.cancelled)
        peer.send_frame(11)
        _, image, _ = await first.added.get()
        self.assertEqual(image.seq, 11)
        first.settle()
        peer.audio.send(Audio(SCOPE, 1, 0, 1, b"still listening", epoch=1))
        await until(lambda: h.media.get("audio") == "live")
        self.assertTrue(first.added.queue.empty())
        first.emit(1, "paused")
        first.content(1, "paused caption")
        self.assertEqual((await peer.commands.get()).kind, "caption")
        peer.events.send(Control(SCOPE, 3, "resume"))
        await until(lambda: not h.paused)
        self.assertTrue(first.added.queue.empty())
        first.emit(0, "stale")
        first.emit(1, "also-stale")
        peer.send_frame(12)
        text, image, _ = await first.added.get()
        self.assertEqual(image.seq, 12)
        self.assertIn("still listening", text)
        first.settle()
        first.emit(2, "fresh")
        command = await peer.commands.get()
        self.assertEqual((command.generation, command.basis.frame.seq), (3, 12))

    async def test_video_timeout_releases_only_old_basis_without_resuming_pause(self):
        peer, engine, h, _ = self.runtime(cadence=Cadence(100), video_timeout=.12)
        peer.send_frame(10)
        turn = await engine.started.get()
        gap = await asyncio.wait_for(peer.commands.get(), 2)
        self.assertEqual(gap.through_seq, 10)
        self.assertEqual(h.media["video"], "stalled")
        turn.emit(0, "old")
        peer.events.send(Control(SCOPE, 1, "pause"))
        await until(lambda: h.paused)
        peer.send_frame(11)
        _, image, _ = await turn.added.get()
        self.assertTrue(h.video_live and h.paused)
        self.assertEqual(image.seq, 11)
        self.assertFalse(h.actions.pending)

    async def test_ready_precedes_first_packet_and_only_accepted_images_count(self):
        class Ready:
            async def recognize(self, chunks, *, status):
                status("ready")
                async for packet in chunks:
                    yield words(packet.seq, "first sentence")
        peer, engine, h, _ = self.runtime(asr=Ready(), media_reports=True)
        ready = await asyncio.wait_for(peer.commands.get(), 2)
        self.assertEqual((ready.source, ready.status, ready.seq), ("asr", "ready", 0))
        peer.send_frame(10)
        turn = await engine.started.get()
        received = await peer.commands.get()
        self.assertEqual((received.status, received.seq), ("ready", 1))
        self.assertTrue(peer.commands.queue.empty())
        turn.emit(0)
        events = [await peer.commands.get(), await peer.commands.get()]
        adopted, = [e for e in events if not isinstance(e, Action)]
        self.assertEqual((adopted.status, adopted.seq), ("applied", 1))

    async def test_audio_failure_recovers_and_eof_does_not_revoke(self):
        class Temporary:
            async def recognize(self, chunks):
                async for chunk in chunks:
                    if chunk.seq == 1:
                        raise IOError
                    yield words(chunk.seq, "recovered")

        peer, engine, h, task = self.runtime(asr=Temporary())
        peer.send_frame(10)
        turn = await engine.started.get()
        self.assertEqual(turn.messages[0]["role"], "system")
        self.assertIn("Stay on standby until the user gives a spoken instruction",
                      turn.messages[1]["content"][1]["text"])
        peer.audio.send(Audio(SCOPE, 1, 0, 1, b"a"))
        await until(lambda: h.media.get("audio") == "OSError")
        peer.audio.send(Audio(SCOPE, 2, 0, 1, b"b"), None)
        await until(lambda: bool(h.inbox.speech))
        peer.send_frame(11)
        self.assertIn("recovered", (await turn.added.get())[0])
        await until(lambda: h.media.get("audio") == "eof")
        turn.settle()
        turn.emit(1)
        self.assertIsInstance(await peer.commands.get(), Action)
        self.assertFalse(task.done())

    async def test_video_eof_blocks_input_but_not_speech_or_display(self):
        peer, engine, h, task = self.runtime()
        peer.send_frame(10)
        turn = await engine.started.get()
        peer.video.send(None)
        await until(lambda: h.media.get("video") == "eof")
        self.assertEqual((await peer.commands.get()).through_seq, 10)
        peer.audio.send(Audio(SCOPE, 1, 0, 1, b"still here"))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        turn.emit(0, "stale")
        turn.content(0, "video lost")
        self.assertEqual((await peer.commands.get()).kind, "caption")
        self.assertFalse(h.actions.pending)
        self.assertFalse(task.done())

    async def test_disconnect_and_reconnect_are_isolated(self):
        peer, engine, _, task = self.runtime()
        peer.send_frame(10)
        first = await engine.started.get()
        first.emit(0)
        click = await peer.commands.get()
        peer.events.send(None)
        await asyncio.wait_for(task, 2)
        self.assertTrue(first.cancelled)
        scope = Scope(SCOPE.session_id, 2)
        new = Grant(scope, True, False, True, True)
        link, _, h, _ = self.runtime(grant=new, engine=engine)
        link.events.send(Receipt(SCOPE, click.action_id, 0, "completed", 100))
        link.send_frame(11)
        from shared.events import Video
        link.video.send(Video(view(1, scope).source, b"new"))
        second = await engine.started.get()
        self.assertIsNot(second.session, first.session)
        self.assertEqual(second.mode, "turn")
        self.assertEqual(second.seq, 1)
        self.assertTrue(link.commands.queue.empty())
        self.assertFalse(h.actions.notes)

    def test_cadence(self):
        for bad in (0, -1, True, float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                Cadence(bad)
        self.assertAlmostEqual(Cadence(2.5, early=False).delay(1, 1.1, True), 0.3)
        self.assertAlmostEqual(Cadence(1000).delay(1, 1, False), 0.001)
        self.assertEqual(Cadence(0.01, True).delay(1, 1, True), 0)
        self.assertEqual(Cadence(0.01).delay(None, 1, False), 0)

    def test_padding_invalid_args_and_stream_gaps_never_reach_peer(self):
        from inference.api import ToolFragment
        desk = Desktop(SCOPE, protocol=Structured())
        v = replace(view(10), content=Region(16, 8, 224, 240))
        self.assertEqual(to_source(v, 16, 8), (0, 0))
        for index, args in enumerate(['{"x":0,"y":9}', '{"x":240,"y":9}',
                                      '{"x":16,"y":true}', '{"x":16,"y":9,"x":20}',
                                      '{"x":16,"y":10,"cmd":"other"}', '{}', None]):
            f = ToolFragment("req", 0, 10, str(index), "click", "commit", 0, arguments_json=args)
            self.assertFalse(desk.plan(f, v, GRANT, 0))
        gap = ToolFragment("req", 0, 10, "gap", "type", "delta", 2, "x", stream="type")
        self.assertFalse(desk.plan(gap, v, GRANT, 0))
        self.assertFalse(desk.plan(replace(gap, offset=0), v, GRANT, 0))
        for name in ("exec_command", "zoom", "unknown"):
            frag = replace(gap, name=name, call_id=name, stream=None, phase="commit",
                           offset=0, arguments_json=json.dumps({"cmd": "noop"}))
            self.assertFalse(desk.plan(frag, v, GRANT, 0))
