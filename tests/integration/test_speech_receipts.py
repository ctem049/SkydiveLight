"""Voice status is out of band. It can neither authorize nor impede an action."""
import asyncio
from dataclasses import replace
import unittest

from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.memory.history import History
from server.observation.live import Cadence, Latest
from server.runtime.live import LiveRuntime
from server.speech.receipts import SpeechReceipts, VoicePolicy
from shared.events import Action, Audio, Scope, SpeechAck
from tests.server.fakes import GRANT, SCOPE, MockEngine, Peer, mock_bridge, observe, words
from tests.server.test_live import OPTIONS, until
from tests.server.test_runtime import ASR, decode


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, policy, *, paired=True, peer=None):
        engine = MockEngine()
        link = peer or Peer()
        mem = History(SCOPE, engine, OPTIONS)
        actions = Desktop(SCOPE, protocol=Structured())
        h = LiveHarness(GRANT, engine.capabilities, actions, mem, bridge_factory=mock_bridge)
        task = asyncio.create_task(LiveRuntime(Cadence(50), voice=policy).serve(
            GRANT, link, harness=h, observer=Latest(SCOPE, decode),
            speech=ASR()))

        async def close():
            link.events.send(None)
            await asyncio.wait_for(task, 2)
        self.addAsyncCleanup(close)
        link.send_frame(10)
        turn = await engine.started.get()
        link.audio.send(Audio(SCOPE, 1, 0, 1, b"next slide" if paired else b"stop"))
        await until(lambda: bool(h.inbox.speech))
        link.send_frame(11)
        _, _, update = await turn.added.get()
        self.assertEqual(update.frame_seq, 11)
        turn.settle("sent")
        self.assertTrue(link.commands.queue.empty())
        self.assertFalse(turn.cancelled)
        return link, turn, h, update

    async def test_confirm_once_after_application_and_honor_frame_pairing(self):
        for paired, policy, early in (
                (True, VoicePolicy(True, True), True), (True, VoicePolicy(True, False), False),
                (False, VoicePolicy(False, True), False), (False, VoicePolicy(True, False), False)):
            with self.subTest(paired=paired, policy=policy):
                link, turn, h, update = await self.start(policy, paired=paired)
                turn.settle()
                turn.emit(1)
                first = await link.commands.get()
                if early:
                    second = await link.commands.get()
                    ack, action = (first, second) if isinstance(first, SpeechAck) else (second, first)
                else:
                    action = first
                    self.assertTrue(link.commands.queue.empty())
                self.assertIsInstance(action, Action)
                turn.end()
                if not early:
                    ack = await link.commands.get()
                self.assertEqual(ack, SpeechAck(SCOPE, "u", 1, turn.id, 1, 11, early))
                await until(lambda: h.state is None)
                self.assertTrue(link.commands.queue.empty())

    async def test_unnegotiated_or_rejected_never_reports(self):
        for policy, status in ((None, "applied"), (VoicePolicy(True, True), "committed_no_output")):
            link, turn, h, update = await self.start(policy)
            turn.settle(status)
            turn.end()
            await until(lambda: bool(h.dispositions))
            self.assertTrue(link.commands.queue.empty())

    async def test_stalled_status_link_cannot_hold_device_command(self):
        class Slow(Peer):
            blocked = asyncio.Event()

            async def dispatch(self, command):
                if isinstance(command, SpeechAck):
                    self.blocked.set()
                    await asyncio.Future()
                await super().dispatch(command)

        link, turn, h, _ = await self.start(VoicePolicy(True, True), peer=Slow())
        turn.settle()
        await asyncio.wait_for(link.blocked.wait(), 2)
        turn.emit(1)
        self.assertIsInstance(await link.commands.get(), Action)
        turn.end()

    async def test_overload_is_bounded_and_revoke_flushes(self):
        receipts = SpeechReceipts(SCOPE, VoicePolicy(True, True, 1))
        foreign = replace(words(2, "private"), scope=Scope("other", 1))
        receipts.applied("r", 1, 4, observe(None, words(1, "one"), foreign), early=True)
        receipts.applied("r", 2, 4, observe(None, words(2, "two")), early=True)
        self.assertEqual(receipts.dropped, 1)
        self.assertEqual(receipts.pending.qsize(), 1)
        receipts.discard()
        self.assertTrue(receipts.pending.empty())
        self.assertFalse(receipts.reported)
