"""Real CLI and separate inference process, synthetic tokens, speech and display."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from deployment.live import Settings
from deployment.resident import open_live
from inference.api import SessionOptions
from inference.ipc import Target, connect
from inference.models import Model
from server.codex.transport import CLI
from server.memory.window import LongContext
from server.observation.live import Cadence
from shared.events import Action, Audio, Control, Overlay, SpeechAck
from tests.integration.test_deployment import ENDPOINT, decode_rgb
from tests.server.fakes import GRANT, SCOPE, Peer, words


class Drafts:
    async def recognize(self, audio):
        async for block in audio:
            yield words(block.seq, block.data.decode(), "draft" if block.seq < 5 else "final",
                        uid=str(min(4, block.seq)))


@asynccontextmanager
async def resident(model, scenario="handoff"):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "resident"
        unix = os.name == "posix"
        # The Windows venv redirector starts a second process. Launch the
        # isolated (-S) interpreter directly so its handshake PID is child.pid.
        python = sys._base_executable if os.name == "nt" and sys.prefix != sys.base_prefix else sys.executable
        child = await asyncio.create_subprocess_exec(
            python, "-B", "-S", "-X", "utf8", "-W", "error",
            "-m", "tests.integration.live_resident", model.name, str(path) if unix else "loopback", scenario,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            pid, port = json.loads(await asyncio.wait_for(child.stdout.readline(), 10))
            if pid == os.getpid() or pid != child.pid:
                raise RuntimeError("expected separate inference process")
            target = Target(path, "synthetic", model.value, "test", 0, ("history_resume",))
            connector = connect if unix else partial(
                connect, _dial=lambda _: asyncio.open_connection("127.0.0.1", port))
            yield target, connector, child.stdin
        finally:
            child.stdin.close()
            try:
                result = await asyncio.wait_for(child.wait(), 8)
            except TimeoutError:
                child.kill()
                await child.wait()
                raise
            if result:
                raise RuntimeError(f"resident exited {result}")


async def wait_for(predicate):
    async with asyncio.timeout(12):
        while not predicate():
            await asyncio.sleep(.005)


class ResidentCLI(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_unpublished_invalid_tool_stays_connected_for_next_frame(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with resident(model, "format_error") as (target, connector, _), asyncio.timeout(30):
                    async with open_live(GRANT, Settings(model, Cadence(2)), ENDPOINT,
                                         foreground=target, background=None, decode=decode_rgb,
                                         cli=cli, connector=connector) as live:
                        h, link = live.harness, Peer()
                        async with asyncio.TaskGroup() as jobs:
                            job = jobs.create_task(live.serve(link, Drafts()))
                            link.audio.send(Audio(SCOPE, 5, 0, 1, b"move"))
                            await wait_for(lambda: bool(h.inbox.speech))
                            link.send_frame(10)
                            await wait_for(lambda: bool(h.results))
                            self.assertEqual(h.results[-1].reason, "error")
                            self.assertIsNone(h.history)
                            ack = await link.commands.get()
                            self.assertIsInstance(ack, SpeechAck)
                            self.assertEqual(ack.frame_seq, 10)
                            self.assertTrue(link.commands.queue.empty())
                            link.send_frame(11)
                            move = await link.commands.get()
                            self.assertIsInstance(move, Action)
                            self.assertEqual((move.basis.frame.seq, move.name), (11, "mousemove"))
                            await wait_for(lambda: len(h.results) == 2)
                            self.assertEqual(h.results[-1].reason, "stop")
                            self.assertEqual(len(h.agent.bridge.exchanges), 1)
                            self.assertTrue(link.commands.queue.empty())
                            link.events.send(Control(SCOPE, 1, "revoke"))
                            await job

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_published_input_and_wait_survive_remote_parser_failure(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with resident(model, "published_error") as (target, connector, _), asyncio.timeout(30):
                    async with open_live(GRANT, Settings(model, Cadence(4)), ENDPOINT,
                                         foreground=target, background=None, decode=decode_rgb,
                                         cli=cli, connector=connector) as live:
                        h, link = live.harness, Peer()
                        async with asyncio.TaskGroup() as jobs:
                            job = jobs.create_task(live.serve(link, Drafts()))
                            link.send_frame(10)
                            move = await asyncio.wait_for(link.commands.get(), 10)
                            self.assertIsInstance(move, Action)
                            self.assertEqual((move.basis.frame.seq, move.name), (10, "mousemove"))
                            await wait_for(lambda: len(h.results) == 1)
                            self.assertEqual(h.results[0].reason, "error")
                            self.assertEqual(len(h.failures[0].published), 2)
                            self.assertIsNone(h.history)
                            self.assertIn(move.action_id, h.actions.pending)
                            link.audio.send(Audio(SCOPE, 5, 0, 1, b"change"))
                            await wait_for(lambda: bool(h.inbox.speech))
                            link.send_frame(11)
                            ack = await asyncio.wait_for(link.commands.get(), 10)
                            self.assertIsInstance(ack, SpeechAck)
                            self.assertEqual(ack.frame_seq, 11)
                            await wait_for(lambda: len(h.results) == 2)
                            self.assertEqual(h.results[-1].reason, "stop")
                            self.assertEqual(len(h.agent.bridge.exchanges), 3)
                            self.assertTrue(link.commands.queue.empty())
                            link.events.send(Control(SCOPE, 1, "revoke"))
                            await job

    async def test_roles_checked_before_use_and_no_implicit_fallback(self):
        async with resident(Model.QWEN) as (target, connector, _):
            settings = Settings(Model.QWEN, Cadence(1))
            kwargs = dict(foreground=target, decode=decode_rgb, cli=CLI(), connector=connector)
            with self.assertRaises(ValueError):
                async with open_live(GRANT, settings, ENDPOINT, **kwargs,
                                     background=replace(target, version="wrong")):
                    self.fail("incompatible version")
            bad = replace(target, rank=2)
            with self.assertRaises(ValueError):
                async with open_live(GRANT, settings, ENDPOINT, **kwargs, background=bad):
                    self.fail("unavailable rank")
            for policy, bg, expected in [(None, bad, "disabled"), (settings.memory, None, "no_background")]:
                async with open_live(GRANT, replace(settings, memory=policy), ENDPOINT, **kwargs,
                                     background=bg) as live:
                    self.assertEqual(live.compaction, expected)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_real_cli_across_resident_handoff_and_client_reconnect(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        policy = LongContext(limit=32000, reserve=1000, threshold=7000, warning=6000,
                             high=12000, target=4900, ideal=5100, handover=5900,
                             emergency=6600, gap=500, min_saved=800, keep=1)
        for model in Model:
            with self.subTest(model=model), self.assertNoLogs("asyncio", level="ERROR"):
                async with resident(model) as (target, connector, _), asyncio.timeout(38):
                    bg = replace(target, rank=1 if model is Model.QWEN else 0)
                    settings = Settings(model, Cadence(2), sampling=SessionOptions(thinking=91),
                                        memory=policy)
                    async with open_live(GRANT, settings, ENDPOINT, foreground=target, background=bg,
                                         decode=decode_rgb, cli=cli, connector=connector) as live:
                        h, link = live.harness, Peer()
                        instance = h.memory.foreground.identity.instance
                        async with asyncio.TaskGroup() as jobs:
                            job = jobs.create_task(live.serve(link, Drafts()))
                            for i in range(1, 5):
                                link.audio.send(Audio(SCOPE, i, 0, 1, bytes([96 + i]) * 1850))
                            await wait_for(lambda: len(h.inbox.speech) == 4)
                            for seq, reports in [(10, 4), (11, 1), (12, 0)]:
                                if seq == 11:
                                    link.audio.send(Audio(SCOPE, 5, 0, 1, b"corrected"))
                                    await wait_for(lambda: bool(h.inbox.speech))
                                link.send_frame(seq)
                                events = [await asyncio.wait_for(link.commands.queue.get(), 12)
                                          for _ in range(1 + reports)]
                                action, = (ev for ev in events if isinstance(ev, Action))
                                self.assertEqual((action.basis.frame.seq, action.name), (seq, "mousemove"))
                                self.assertEqual(json.loads(action.arguments_json), {"x": 21, "y": 41})
                                acks = [ev for ev in events if isinstance(ev, SpeechAck)]
                                self.assertEqual(len(acks), reports)
                                self.assertTrue(all(a.frame_seq == seq and not a.early
                                                    and a.request_id == action.basis.request_id for a in acks))
                                await wait_for(lambda: h.memory.step == seq - 9)
                                self.assertEqual(h.results[-1].options.thinking, 91)
                                self.assertEqual(h.results[-1].request_id, action.basis.request_id)
                                if seq == 11:
                                    original_cli = h.agent.bridge
                                    self.assertIsNotNone(h.memory.job)
                                    ready = await h.memory.job
                                    self.assertEqual(ready.cursor, 2)
                            self.assertEqual(h.memory.generation, 1)
                            self.assertEqual(h.memory.foreground.identity.rank, bg.rank)
                            self.assertEqual(h.session.frame_counts, (2, 0))
                            self.assertIsNot(h.agent.bridge, original_cli)
                            self.assertEqual(len(original_cli.exchanges), 2)
                            self.assertEqual(len(h.agent.bridge.exchanges), 1)
                            self.assertTrue(link.commands.queue.empty())
                            self.assertEqual(len(h.actions.pending), 3)
                            link.events.send(Control(SCOPE, 1, "revoke"))
                            await job
                        self.assertTrue(link.closed)
                        self.assertEqual(h.memory.close_errors, 0)
                    async with connector(target) as again:
                        self.assertEqual(again.identity.instance, instance)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_frame_cut_and_first_character_cross_process_before_tool_closes(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with resident(model, "stream") as (target, connector, gate), asyncio.timeout(30):
                    settings = Settings(model, Cadence(10), language="en")
                    async with open_live(GRANT, settings, ENDPOINT, foreground=target,
                                         background=None, decode=decode_rgb, cli=cli,
                                         connector=connector) as live, asyncio.TaskGroup() as jobs:
                        h, link = live.harness, Peer()
                        job = jobs.create_task(live.serve(link, Drafts()))
                        link.send_frame(10)
                        caption = await asyncio.wait_for(link.commands.queue.get(), 12)
                        self.assertIsInstance(caption, Overlay)
                        link.audio.send(Audio(SCOPE, 5, 0, 1, b"new input"))
                        await wait_for(lambda: bool(h.inbox.speech))
                        link.send_frame(11)
                        early = model is Model.QWEN
                        events = [await link.commands.get() for _ in range(2 + int(early))]
                        move, first = [e for e in events if isinstance(e, Action)]
                        self.assertEqual((move.name, move.basis.frame.seq, move.basis.revision),
                                         ("mousemove", 10, 0))
                        self.assertEqual((first.name, first.basis.frame.seq, first.basis.revision),
                                         ("type", 11, 1))
                        self.assertEqual(first.basis.request_id, move.basis.request_id)
                        self.assertFalse(h.turn.closed)
                        self.assertTrue(link.commands.queue.empty())
                        gate.write(b"finish\n")
                        await gate.drain()
                        events += [await link.commands.get() for _ in range(2 - int(early))]
                        ack, = [e for e in events if isinstance(e, SpeechAck)]
                        self.assertEqual((ack.request_id, ack.frame_seq, ack.revision, ack.early),
                                         (first.basis.request_id, 11, 1, early))
                        last, = [e for e in events if isinstance(e, Action) and e not in (move, first)]
                        self.assertEqual(last.basis, first.basis)
                        for action, char in ((first, "你"), (last, "好")):
                            payload = json.loads(action.arguments_json)
                            self.assertEqual(payload, {"text": char, "delay_ms": 2, "allow_paste": True})
                        await wait_for(lambda: bool(h.results))
                        self.assertEqual(len(h.agent.bridge.exchanges), 2)
                        self.assertEqual(h.session.frame_counts, (2, 0))
                        self.assertEqual(first.action_id, last.action_id)
                        self.assertEqual((first.phase, last.phase), ("begin", "commit"))
                        self.assertEqual(len(h.actions.pending), 2)
                        link.events.send(Control(SCOPE, 1, "revoke"))
                        await job
