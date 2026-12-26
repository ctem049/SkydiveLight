"""Synthetic trailing speech, early acknowledgements and generation isolation."""
import asyncio
from types import SimpleNamespace
import unittest

from server.runtime.speech import SpeechPeriods
from server.speech.receipts import SpeechReceipts, VoicePolicy
from shared.events import Audio, AudioBoundary, Control
from tests.server.fakes import GRANT, SCOPE, observe, words
from tests.server.test_live import until


class Drain(unittest.IsolatedAsyncioTestCase):
    def start(self, delay, timeout=5):
        self.outputs, self.status = [], []
        self.ready = asyncio.Event()
        ready = self.ready

        class ASR:
            async def recognize(self, source, *, status):
                async for chunk in source:
                    if chunk.epoch:
                        ready.set()
                        yield words(1, "later", uid="b")
                    else:
                        await asyncio.sleep(delay)
                        yield words(1, "earlier", uid="a")

        harness = SimpleNamespace(grant=GRANT, paused=False, revoked=False,
                                  media={}, ingest=self.outputs.append)
        self.reader = SpeechPeriods(harness, ASR(), self.status.append,
                                    drain_seconds=.01, final_seconds=timeout)
        self.reader._start()
        self.reader.feed(Audio(SCOPE, 1, 0, 1, b"a"))
        self.reader.change(AudioBoundary(SCOPE, 1, "muted", 1))
        self.addCleanup(self.reader._stop)

    async def test_failed_worker_stops_accepting_audio_and_reopen_is_fresh(self):
        counts, status = [], []

        class Broken:
            async def recognize(self, source, *, status):
                counts.append(1)
                if len(counts) <= 3:
                    raise ConnectionError()
                async for chunk in source:
                    yield words(1, "after reopen")

        harness = SimpleNamespace(grant=GRANT, paused=False, revoked=False,
                                  media={}, ingest=lambda item: counts.append(2))
        reader = SpeechPeriods(harness, Broken(), status.append)
        reader._start()
        self.addCleanup(reader._stop)
        failed = reader.periods[0]
        await asyncio.wait_for(failed.worker, 1)
        self.assertEqual([s.status for s in status], ["unavailable"])
        for seq in range(60):
            reader.feed(Audio(SCOPE, seq, 0, 1, b"a"))
        self.assertTrue(failed.closed)
        self.assertLessEqual(failed.queue.qsize(), 1)
        reader.change(AudioBoundary(SCOPE, 1, "muted", 59))
        reader.change(AudioBoundary(SCOPE, 2, "live", 59))
        reader.feed(Audio(SCOPE, 60, 0, 1, b"a", epoch=2))
        await until(lambda: counts[-1] == 2)
        self.assertEqual(counts, [1, 1, 1, 1, 2])

    async def test_late_final_still_arrives_in_order_across_reopen(self):
        for delay in (1.9, 2.5, 4.0):
            with self.subTest(delay=delay):
                self.start(delay)
                self.reader.change(AudioBoundary(SCOPE, 2, "live", 1))
                self.reader.feed(Audio(SCOPE, 2, 0, 1, b"b", epoch=2))
                await asyncio.wait_for(self.ready.wait(), .5)
                self.assertFalse(self.outputs)
                async with asyncio.timeout(5):
                    while len(self.outputs) != 2:
                        await asyncio.sleep(.02)
                self.assertEqual([o.speech[0].text for o in self.outputs], ["earlier", "later"])
                self.reader._stop()

    async def test_expired_old_tail_cannot_replace_a_new_success(self):
        self.start(.8, timeout=.09)
        self.reader.change(AudioBoundary(SCOPE, 2, "live", 1))
        self.reader.feed(Audio(SCOPE, 2, 0, 1, b"b", epoch=2))
        await until(lambda: bool(self.outputs))
        self.assertEqual([o.speech[0].text for o in self.outputs], ["later"])
        self.assertEqual([(e.seq, e.status) for e in self.status], [(2, "final")])
        self.assertEqual(self.reader.harness.media["audio"], "live")

    async def test_timeout_and_cancel_do_not_resurrect(self):
        self.start(1, timeout=.03)
        await until(lambda: self.reader.harness.media.get("audio") == "final_timeout")
        self.assertEqual(self.status[-1].status, "incomplete")
        self.assertFalse(self.outputs)
        self.start(.03)
        self.reader.change(Control(SCOPE, 1, "cancel", audio_epoch=2))
        await asyncio.sleep(.06)
        self.assertFalse(self.outputs)

    async def test_early_report_must_match_terminal_and_retry_only_status(self):
        reports = SpeechReceipts(SCOPE, VoicePolicy(True, True))
        item = observe(7, words(1, "move"))
        reports.applied("A", 0, 7, item, early=True)
        reports.applied("B", 1, 8, item, early=False)
        reports.finished()
        self.assertEqual(list(reports.conflicts), [("A", 0, "revision_mismatch")])
        attempts = []

        async def dispatch(event):
            attempts.append(event)
            if len(attempts) == 1:
                raise OSError

        worker = asyncio.create_task(reports.send(SimpleNamespace(dispatch=dispatch)))
        try:
            await asyncio.wait_for(reports.pending.join(), 1)
            self.assertEqual((reports.failed, reports.delivered), (1, 1))
            self.assertEqual(attempts[0], attempts[1])
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        reports.applied("C", 2, 7, item, early=True)
        reports.finished()
        self.assertEqual(reports.conflicts[-1], ("C", 2, "missing_terminal"))
