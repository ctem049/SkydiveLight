"""No HTTP client installation, ASR model, microphone or OS hook required."""

import asyncio
from contextlib import asynccontextmanager
import json
import unittest

from server.speech.gateway import Sentence, Transcriber, stream
from server.speech.asr import SpeechSettings, SocketRecognizer
from tests.server.fakes import SCOPE
from tests.server.test_asr import packet


class Endpoint:
    def __init__(self, pause=False):
        self.pause = pause
        self.started = asyncio.Event()
        self.live = self.closed = 0
        self.model = "local"

    @asynccontextmanager
    async def stream(self, method, path, data, files):
        if self.live:
            raise BufferError("previous response not returned")
        self.live += 1
        try:
            yield self
        finally:
            self.closed += 1
            self.live -= 1

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        self.started.set()
        if self.pause:
            await asyncio.Event().wait()
        for token in ("点击", " blue", ""):
            choice = {"delta": {"content": token}, "finish_reason": None if token else "stop"}
            yield "data: " + json.dumps(dict(id="test", model=self.model, choices=[choice]))
        yield "data: [DONE]"


class Gateway(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_after_open_releases_before_reuse(self):
        api = Endpoint(True)
        for n in range(12):
            api.started.clear()
            item = Sentence(str(n), Transcriber(api, "local"), lambda _: None, SpeechSettings(), 1)
            item.add(1, packet(1).data)
            await asyncio.wait_for(api.started.wait(), 1)
            await item.close()
            self.assertEqual(api.live, 0)
        self.assertEqual(api.closed, 12)
        api.pause = False
        self.assertEqual(await Transcriber(api, "local")(packet(1).data, lambda _: None), "点击 blue")
        api.model = "foreign"
        with self.assertRaises(ValueError):
            await Transcriber(api, "local")(packet(1).data, lambda _: None)
        self.assertEqual(api.live, 0)

    async def test_superseded_result_cannot_confirm_or_replay(self):
        ready, finish = asyncio.Event(), asyncio.Event()
        events, sizes = [], []

        async def decode(pcm, preview):
            sizes.append(len(pcm))
            ready.set()
            await finish.wait()
            text = str(len(pcm))
            preview(text)
            return text

        item = Sentence("test", decode, events.append, SpeechSettings(), 1)
        item.add(1, packet(1).data)
        await ready.wait()
        for i in range(2, 32):
            item.add(i, packet(i).data)
        item.end()
        finish.set()
        await item.task
        self.assertEqual(sizes, [640, 640 * 31])
        self.assertEqual([x["kind"] for x in events], ["speech_start", "partial", "final"])
        self.assertEqual(events[-1]["text"], str(640 * 31))
        self.assertEqual(events[-1]["voice"], 31)

    async def test_two_sources_independent_with_silence_and_short_windows(self):
        settings = SpeechSettings(silence_ms=40)
        handlers = set()

        async def accept(reader, writer):
            task = asyncio.current_task()
            handlers.add(task)
            try:
                await stream(reader, writer, Transcriber(Endpoint(), "local"), settings, 2, 3)
            finally:
                writer.close()
                handlers.discard(task)

        async def samples(value):
            for i, n in enumerate([0, 0, 0, value, value, value, 0, 0], 1):
                yield packet(i, n)

        async def probe(port, value):
            recognizer = SocketRecognizer(SCOPE, connect=lambda: asyncio.open_connection("127.0.0.1", port),
                                          settings=settings)
            return [e async for e in recognizer.recognize(samples(value))]

        async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            results = await asyncio.wait_for(asyncio.gather(probe(port, 300), probe(port, -900)), 4)
            for events in results:
                self.assertEqual([x.text for x in events if x.kind == "final"], ["点击 blue"])
                self.assertEqual(events[0].kind, "draft")
            self.assertNotEqual(results[0][0].utterance_id, results[1][0].utterance_id)
            await asyncio.wait_for(asyncio.gather(*handlers), 2)
