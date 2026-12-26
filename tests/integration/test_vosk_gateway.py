"""No native library needed to verify the lifetime and byte accounting."""
import asyncio
import threading
import unittest

from deployment.vosk_gateway import OnlineSentence
from server.speech.asr import SpeechSettings
from tests.server.test_asr import packet


class Online(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        self.calls = []
        self.started, self.release = threading.Event(), threading.Event()
        self.closed = False
        self.sentence = OnlineSentence("test", lambda: self, self.events.append, SpeechSettings(), 2)

    def feed(self, data, final):
        self.calls.append((data, final))
        self.started.set()
        if not self.release.wait(2):
            raise TimeoutError
        if final:
            return "你好"

    def close(self):
        self.closed = True

    async def test_end_during_decode_drains_tail_exactly_once(self):
        blocks = [packet(i, 400 + i).data for i in range(10)]
        for i, data in enumerate(blocks, 1):
            self.sentence.add(i, data)
            if i == 2:
                self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        self.sentence.end()
        self.release.set()
        await self.sentence.task
        self.assertEqual(b"".join(data for data, _ in self.calls), b"".join(blocks))
        self.assertEqual([final for _, final in self.calls], [False, True])
        self.assertEqual([r["kind"] for r in self.events], ["speech_start", "final"])
        self.assertEqual(self.events[-1]["text"], "你好")
        await self.sentence.close()
        self.assertTrue(self.closed)

    async def test_cancel_does_not_free_busy_decoder_or_publish_final(self):
        for i in (1, 2):
            self.sentence.add(i, packet(i).data)
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        closing = asyncio.create_task(self.sentence.close())
        await asyncio.sleep(0)
        self.assertFalse(closing.done() or self.closed)
        self.release.set()
        await closing
        self.assertTrue(self.closed)
        self.assertEqual([r["kind"] for r in self.events], ["speech_start"])

    async def test_cancelled_cleanup_waits_for_native_return(self):
        self.sentence.add(1, packet(1).data)
        self.sentence.end()
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        closing = asyncio.create_task(self.sentence.close())
        await asyncio.sleep(0)
        closing.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await closing
        self.assertFalse(self.closed)
        self.release.set()
        await self.sentence.task
        self.assertTrue(self.closed)
        self.assertEqual([r["kind"] for r in self.events], ["speech_start"])

    async def test_silence_and_sub_batch_utterance(self):
        silent = OnlineSentence("quiet", None, self.events.append, SpeechSettings(), 8, 2)
        for i in (1, 2):
            silent.add(i, packet(i, 0).data)
        self.assertEqual(self.events[-1]["kind"], "no_speech")
        await silent.close()
        self.sentence.add(1, packet(1).data)
        self.sentence.end()
        self.release.set()
        await self.sentence.task
        await self.sentence.close()
        self.assertEqual(self.calls, [(packet(1).data, True)])
