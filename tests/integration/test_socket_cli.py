"""Real local CLI and sockets, scripted ASR responses and generated model tokens."""

import asyncio
from base64 import b64decode
from contextlib import asynccontextmanager
from functools import partial
import json
import os
import unittest

from deployment.live import Settings
from deployment.resident import open_live
from inference.models import Model
from server.codex.transport import CLI
from server.observation.live import Cadence
from server.runtime.audio import DecodedPCM
from server.speech.asr import SocketRecognizer
from shared.events import Action, Control, Overlay, SpeechAck
from tests.integration.test_audio_input import block
from tests.integration.test_deployment import ENDPOINT, decode_rgb
from tests.integration.test_resident_cli import resident, wait_for
from tests.server.fakes import GRANT, SCOPE, Peer


@asynccontextmanager
async def worker():
    """Lose a socket after a preview and confirm a new sentence on the next one."""
    received = []
    disconnect = asyncio.Event()

    async def handle(reader, writer):
        packets = []
        received.append(packets)
        try:
            while line := await reader.readline():
                msg = json.loads(line)
                reply = {"uid": msg["uid"]}
                if msg["op"] == "start":
                    reply.update(kind="ready")
                else:
                    assert msg["op"] == "audio" and msg["seq"] == len(packets) + 1
                    packets.append(b64decode(msg["pcm"], validate=True))
                    if len(received) == 1:
                        reply.update(kind="partial", rev=1, text="old draft")
                    elif len(packets) == 4:
                        reply.update(kind="final", rev=1, text="new input", seq=4, voice=4)
                    else:
                        continue
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
                if reply["kind"] == "partial":
                    await disconnect.wait()
                    break
        finally:
            writer.close()
            await writer.wait_closed()

    async with asyncio.TaskGroup() as jobs:
        def accept(reader, writer):
            jobs.create_task(handle(reader, writer))
        async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            connect = partial(asyncio.open_connection, "127.0.0.1", port)
            yield DecodedPCM(SocketRecognizer(SCOPE, connect=connect)), received, disconnect


@unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
class SocketCLI(unittest.IsolatedAsyncioTestCase):
    async def test_reconnect_speech_within_one_cli_generation(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                settings = Settings(model, Cadence(10), language="en")
                async with asyncio.timeout(30), resident(model, "stream") as (target, connector, gate):
                    async with open_live(GRANT, settings, ENDPOINT, foreground=target,
                                         background=None, decode=decode_rgb, cli=cli,
                                         connector=connector) as live, worker() as service:
                        speech, received, disconnect = service
                        link, h = Peer(), live.harness
                        async with asyncio.TaskGroup() as jobs:
                            job = jobs.create_task(live.serve(link, speech))
                            link.send_frame(10)
                            self.assertIsInstance(await link.commands.queue.get(), Overlay)
                            link.audio.send(block(40))
                            await wait_for(lambda: bool(h.inbox.speech))
                            self.assertIn("old draft", [t.text for t in h.inbox.speech.values()])
                            disconnect.set()
                            await wait_for(lambda: h.media.get("audio") == "ConnectionError"
                                           and not h.inbox.speech)
                            link.audio.send(block(41), block(44))
                            await wait_for(lambda: bool(h.inbox.speech))
                            self.assertEqual(received, [[block(40).data],
                                             [block(41).data, bytes(640), bytes(640), block(44).data]])
                            link.send_frame(11)
                            before = 3 if model is Model.QWEN else 2
                            replies = [await link.commands.queue.get() for _ in range(before)]
                            move, first = [r for r in replies if isinstance(r, Action)]
                            self.assertEqual((move.basis.frame.seq, first.basis.frame.seq), (10, 11))
                            self.assertEqual(move.basis.request_id, first.basis.request_id)
                            self.assertFalse(h.turn.closed)
                            speech_item, = h.state.inputs[first.basis.revision].original.speech
                            self.assertEqual((speech_item.kind, speech_item.text), ("final", "new input"))
                            gate.write(b"finish\n")
                            await gate.drain()
                            replies += [await link.commands.queue.get() for _ in range(4 - before)]
                            ack, = [r for r in replies if isinstance(r, SpeechAck)]
                            self.assertEqual(ack.utterance_id, speech_item.utterance_id)
                            self.assertEqual(ack.early, model is Model.QWEN)
                            await wait_for(lambda: bool(h.results))
                            self.assertEqual(len(h.agent.bridge.exchanges), 2)
                            self.assertEqual(len(h.actions.pending), 2)
                            link.events.send(Control(SCOPE, 1, "revoke"))
                            await job
                        self.assertTrue(link.closed)
