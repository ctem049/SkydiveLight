"""Audio receiver ownership and damaged speech, without microphones or RPCs."""
import asyncio
from dataclasses import replace
import unittest

from server.harness.inbox import Inbox
from server.observation.live import Cadence, Schedule
from server.runtime.audio import DecodedPCM
from server.speech.receipts import SpeechReceipts, VoicePolicy
from shared.events import Audio, AudioBoundary, Control, Scope
from tests.server.fakes import GRANT, SCOPE, observe, words
from tests.server.test_live import until
from tests.server import test_runtime


def block(seq, scope=SCOPE):
    return Audio(scope, seq, seq * 20_000_000, 20_000_000, b"\x01\x00" * 320)


class LostConnection:
    """Worker closes its response stream while a read from the peer is still pending."""
    def __init__(self):
        self.seen = []

    async def recognize(self, audio):
        async for packet in audio:
            self.seen.append(packet.seq)
            if len(self.seen) == 1:
                read = asyncio.create_task(anext(audio))
                await asyncio.sleep(0)
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)
                raise ConnectionError
            yield words(packet.seq, "next utterance")


class InputTests(unittest.IsolatedAsyncioTestCase):
    runtime = test_runtime.RuntimeTests.runtime
    stop = test_runtime.RuntimeTests.stop

    async def test_future_audio_quarantined_until_pause_and_only_latest_final_released(self):
        seen = []
        class Two:
            async def recognize(self, audio):
                async for packet in audio:
                    seen.append(packet.seq)
                    yield words(1, "draft", "draft", str(packet.seq))
                    yield words(2, packet.data.decode(), "final", str(packet.seq))

        peer, engine, h, _ = self.runtime(asr=Two())
        peer.send_frame(10)
        turn = await engine.started.get()
        peer.audio.send(replace(block(1), epoch=1, data=b"first"))
        await until(peer.audio.queue.empty)
        self.assertFalse(seen)
        peer.events.send(Control(SCOPE, 1, "pause", audio_epoch=1))
        peer.audio.send(replace(block(2), epoch=0, data=b"late"),
                        replace(block(3), epoch=1, data=b"second"))
        await until(lambda: seen == [1, 3])
        self.assertFalse(h.inbox.speech or turn.added.queue.qsize())
        peer.events.send(Control(SCOPE, 2, "resume", audio_epoch=2),
                         Control(SCOPE, 2, "resume", audio_epoch=2))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(11)
        message, _, _ = await turn.added.get()
        self.assertIn("second", message)
        self.assertNotIn("first", message)
        self.assertNotIn("draft", message)
        turn.settle()
        peer.audio.send(replace(block(4), epoch=1, data=b"late"))
        await until(peer.audio.queue.empty)
        self.assertEqual(seen, [1, 3])

    async def test_normal_mute_drains_authorized_tail_not_newer_audio(self):
        class AtEnd:
            async def recognize(self, audio):
                parts = [p.data.decode() async for p in audio]
                yield words(1, " ".join(parts))
        peer, engine, h, _ = self.runtime(asr=AtEnd())
        peer.send_frame(10)
        turn = await engine.started.get()
        peer.audio.send(replace(block(1), data=b"last"))
        peer.events.send(AudioBoundary(SCOPE, 1, "muted", 2))
        await until(peer.events.queue.empty)
        peer.audio.send(replace(block(2), data=b"word"), replace(block(3), data=b"late"))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(11)
        message, _, _ = await asyncio.wait_for(turn.added.get(), 2)
        self.assertIn("last word", message)
        self.assertNotIn("late", message)

    async def test_audio_disabled_keeps_track_and_recognizer_closed(self):
        recognizer = LostConnection()
        peer, engine, _, _ = self.runtime(grant=replace(GRANT, audio=False), asr=recognizer)
        peer.audio.send(block(1))
        peer.send_frame(10)
        turn = await engine.started.get()
        turn.emit(0)
        await peer.commands.get()
        self.assertFalse(recognizer.seen)
        self.assertEqual(peer.audio.queue.qsize(), 1)

    async def test_audio_open_failure_is_confined_to_that_track(self):
        def unavailable():
            raise ConnectionError()

        peer, engine, h, task = self.runtime()
        peer.audio = unavailable
        peer.send_frame(10)
        await until(lambda: "audio" in h.media or task.done())
        self.assertEqual(h.media["audio"], "ConnectionError")
        turn = await engine.started.get()
        turn.emit(0)
        await peer.commands.get()
        self.assertFalse(task.done())

    async def test_applied_withdrawal_is_a_correction_not_a_control(self):
        class Draft:
            async def recognize(self, audio):
                async for packet in audio:
                    yield (words(1, "stop", "draft") if packet.seq == 1
                           else words(2, "", "retract"))

        peer, engine, h, _ = self.runtime(asr=Draft())
        peer.send_frame(10)
        turn = await engine.started.get()
        turn.emit(0)
        action = await peer.commands.get()
        peer.audio.send(block(1))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(11)
        self.assertIn("stop", (await turn.added.get())[0])
        turn.settle()
        peer.audio.send(block(2))
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(12)
        self.assertIn("Previous partial withdrawn", (await turn.added.get())[0])
        self.assertEqual(h.generation, 0)
        self.assertIn(action.action_id, h.actions.pending)
        self.assertFalse(h.paused or h.revoked)
        turn.settle()

    async def test_repair_only_short_gaps_with_silence(self):
        async def chunks():
            for seq in (5, 7, 10, 9, 10, 14):
                yield block(seq)

        for repair, expected in ((0, [5, 7, 10, 14]), (2, [5, 6, 7, 8, 9, 10, 14])):
            stream = DecodedPCM(LostConnection(), repair_packets=repair)
            items = [i async for i in stream.packets(chunks())]
            self.assertEqual([item.seq for item in items], expected)
            for item in items:
                self.assertEqual(item.captured_ns, item.seq * item.duration_ns)
                if item.seq in (6, 8, 9):
                    self.assertEqual(item.data, bytes(640))
                else:
                    self.assertEqual(item, block(item.seq))

    async def test_pcm_rejects_invalid_packet_and_epoch_change(self):
        async def chunks(bad):
            yield block(1)
            yield bad

        pcm = DecodedPCM(LostConnection())
        for bad in (block(2, Scope("new", 2)), Audio(SCOPE, 2, 0, 1, b"wrong")):
            with self.assertRaises(ValueError):
                _ = [p async for p in pcm.packets(chunks(bad))]

    def test_only_visible_draft_needs_a_withdrawal_message(self):
        inbox = Inbox(GRANT, Schedule(Cadence(2)))
        inbox.put(observe(10, words(1, "press", "draft")))
        item, _ = inbox.select(active=False)
        inbox.begin(item)
        inbox.put(observe(None, words(2, "", "retract")))
        inbox.finish(early=True)
        inbox.put(observe(11, words(3, "late", "final")))
        update, _ = inbox.select(active=False)
        self.assertIn("Previous partial withdrawn", update.speech_prompt)
        self.assertNotIn("press", update.speech_prompt)
        receipts = SpeechReceipts(SCOPE, VoicePolicy(True, True))
        receipts.applied("r", 0, 11, update, early=False)
        self.assertTrue(receipts.pending.empty())
        inbox.begin(update)
        self.assertFalse(inbox.exposed or inbox.base or inbox.speech)

    async def test_cancelled_worker_read_does_not_end_media_track(self):
        asr = LostConnection()
        peer, engine, h, task = self.runtime(asr=asr)
        peer.send_frame(10)
        turn = await engine.started.get()
        peer.audio.send(block(6))
        await until(lambda: h.media.get("audio") == "ConnectionError")
        peer.audio.send(block(1, Scope("other", 1)), block(6), block(7), None)
        await until(lambda: bool(h.inbox.speech))
        self.assertTrue(turn.added.queue.empty())
        peer.send_frame(11)
        text, _, _ = await turn.added.get()
        self.assertIn("next utterance", text)
        self.assertEqual(asr.seen, [6, 7])
        self.assertFalse(h.revoked or task.done())
        turn.settle()

    async def test_pending_receive_ends_on_disconnect(self):
        source_closed = asyncio.Event()
        async def track():
            try:
                yield block(9)
                await asyncio.Event().wait()
            finally:
                source_closed.set()
        peer, _, h, task = self.runtime(asr=LostConnection())
        peer.audio = track
        await until(lambda: h.media.get("audio") == "ConnectionError")
        self.assertFalse(source_closed.is_set())
        peer.events.send(None)
        await asyncio.wait_for(task, 2)
        self.assertTrue(source_closed.is_set())

    def test_retire_only_matching_unsent_preview(self):
        inbox = Inbox(GRANT, Schedule(Cadence(2)))
        inbox.put(observe(None, words(1, "stop", "draft"), words(2, "next", "draft", "b")))
        for t in (words(2, "", "retract"), words(1, "late", "draft")):
            inbox.put(observe(None, t))
        self.assertEqual(list(inbox.speech), ["b"])
        self.assertEqual(inbox.preview.utterance_id, "b")
        self.assertEqual(inbox.select(active=True), (None, None))

    def test_retired_inflight_draft_cannot_be_restored(self):
        inbox = Inbox(GRANT, Schedule(Cadence(2)))
        inbox.put(observe(10, words(1, "press", "draft")))
        item, _ = inbox.select(active=False)
        inbox.sent(item)
        inbox.put(observe(None, words(2, "", "retract")))
        inbox.restore(item)
        self.assertFalse(inbox.speech)
        self.assertEqual(inbox.view.source.seq, 10)
