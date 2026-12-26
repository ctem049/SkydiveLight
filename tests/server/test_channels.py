"""Independent transport pressure, cancellation boundaries and device evidence."""

import asyncio
from dataclasses import replace
import json
import unittest

from shared.events import Action, Control, Overlay, Receipt
from server.actions.channels import Capacity, Channels
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.memory.history import History
from server.observation.live import Cadence, Latest
from server.runtime.live import LiveRuntime
from tests.server.fakes import GRANT, SCOPE, MockEngine, Peer, mock_bridge, view
from tests.server.test_live import EXTENDED
from tests.server.test_actions import command as js, payload
from tests.server.test_live import OPTIONS, until
from tests.server.test_runtime import ASR, decode


class BlockedPeer(Peer):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.inflight = None

    async def dispatch(self, item):
        if isinstance(item, self.block):
            self.inflight = item
            self.started.set()
            await self.release.wait()
        await super().dispatch(item)


class PlanFixture(Structured):
    from server.actions.protocol import Tool
    tools = Structured.tools + (Tool("batch", "input", "batch", {}, ()), Tool("keypair", "input", "pair", {}, ()))

    def decode(self, fragment, prefix, view):
        from shared.actions import Operation
        if fragment.name == "keypair":
            return [Operation("keydown", {"chords": [["Control_L"]]}), Operation("mousedown", {"button": 1})]
        if fragment.name == "batch":
            return [Operation("key", {"chords": [[k]]}) for k in "abcd"]
        return super().decode(fragment, prefix, view)


def command():
    return replace(js(""), name="click", arguments_json='{"x":1,"y":1}')


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, peer, *, capacity=Capacity(), protocol=None):
        engine = MockEngine()
        actions = Desktop(SCOPE, protocol=protocol or Structured())
        memory = History(SCOPE, engine, OPTIONS)
        harness = LiveHarness(GRANT, engine.capabilities, actions, memory,
                              bridge_factory=mock_bridge, capacity=capacity)
        job = asyncio.create_task(LiveRuntime(Cadence(100)).serve(
            GRANT, peer, harness=harness, observer=Latest(SCOPE, decode),
            speech=ASR()))

        async def close():
            peer.events.send(None)
            await asyncio.wait_for(job, 2)
            self.assertTrue(peer.closed)

        self.addAsyncCleanup(close)
        peer.send_frame(10)
        return harness, await engine.started.get()

    async def test_slow_input_does_not_block_display_or_observation(self):
        peer = BlockedPeer(Action)
        h, turn = await self.start(peer, capacity=Capacity(inputs=1))
        turn.emit(0, "first")
        await asyncio.wait_for(peer.started.wait(), 2)
        turn.emit(0, "full")
        turn.content(0, "still rendering")
        self.assertIsInstance(await peer.commands.get(), Overlay)
        self.assertEqual(len(h.actions.pending), 1)
        peer.send_frame(11)
        feedback, _, _ = await turn.added.get()
        self.assertIn("not sent (desktop input queue full)", feedback)
        self.assertIn("click pending", feedback)
        turn.settle()
        peer.release.set()
        sent = await peer.commands.get()
        self.assertEqual(sent, peer.inflight)
        self.assertEqual(sent.basis.frame.seq, 10)
        self.assertTrue(h.commands.empty())
        turn.end()
        await until(lambda: bool(h.results))
        self.assertEqual([r["content"] for r in h.tool_results],
                         ["", "Rejected by Harness (desktop input queue full)"])

    async def test_slow_display_does_not_block_input_or_emergency_stop(self):
        peer = BlockedPeer(Overlay)
        h, turn = await self.start(peer)
        turn.content(0, "busy")
        await asyncio.wait_for(peer.started.wait(), 2)
        turn.emit(0, "click")
        click = await peer.commands.get()
        self.assertIsInstance(click, Action)
        peer.events.send(Control(SCOPE, 1, "revoke"))
        await until(lambda: peer.closed)
        self.assertFalse(h.actions.pending)
        self.assertTrue(h.revoked and turn.cancelled)

    async def test_pause_separates_unsent_from_uncertain_and_accepts_late_evidence(self):
        peer = BlockedPeer(Action)
        h, turn = await self.start(peer, capacity=Capacity(inputs=2))
        turn.emit(0, "first")
        await asyncio.wait_for(peer.started.wait(), 2)
        turn.emit(0, "queued")
        await until(lambda: h.commands.qsize() == 1)
        peer.events.send(Control(SCOPE, 1, "pause"))
        await until(lambda: h.paused)
        self.assertTrue(h.commands.empty())
        status = h.actions.feedback(view(11))
        self.assertIn("#1 click unknown (pause", status)
        self.assertIn("#2 click not_sent (pause)", status)
        self.assertEqual(len(h.actions.pending), 1)
        peer.release.set()
        action = await peer.commands.get()
        peer.events.send(Receipt(SCOPE, action.action_id, 1, "completed", 12))
        await until(lambda: peer.events.queue.empty())
        self.assertIn(action.action_id, h.actions.pending)
        peer.events.send(Receipt(SCOPE, action.action_id, 0, "partial", 12, "local takeover"))
        await until(lambda: not h.actions.pending)
        self.assertIn("#1 click partial (local takeover)", h.actions.feedback(view(13)))
        peer.events.send(Control(SCOPE, 2, "resume", changed_ns=13))
        await until(lambda: not h.paused)
        self.assertTrue(peer.commands.queue.empty())

    async def test_manual_control_retires_unstarted_input_and_keeps_captions(self):
        peer = BlockedPeer(Action)
        h, turn = await self.start(peer)
        turn.emit(0, "first")
        await asyncio.wait_for(peer.started.wait(), 2)
        turn.emit(0, "queued")
        await until(lambda: h.commands.qsize() == 1)
        peer.events.send(Control(SCOPE, 0, "manual", changed_ns=11))
        await until(lambda: h.actions.manual)
        turn.content(0, "visible")
        self.assertIsInstance(await peer.commands.get(), Overlay)
        text = h.actions.feedback(view(12))
        self.assertIn("not_sent (user took control)", text)
        self.assertIn("unknown (user took control", text)
        self.assertTrue(h.commands.empty())

    async def test_revoke_keeps_distinct_terminal_evidence_without_replay(self):
        peer = BlockedPeer(Action)
        h, turn = await self.start(peer)
        turn.emit(0, "inflight")
        await asyncio.wait_for(peer.started.wait(), 2)
        turn.emit(0, "queued")
        await until(lambda: h.commands.qsize() == 1)
        peer.events.send(Control(SCOPE, 0, "revoke"))
        await until(lambda: peer.closed)
        self.assertEqual([s for _, _, s, _ in h.actions.outcomes], ["not_sent", "unknown"])
        self.assertTrue(h.commands.empty())
        self.assertFalse(h.actions.pending)
        self.assertTrue(peer.commands.queue.empty())

    async def test_display_error_is_local(self):
        class Fault(Peer):
            async def dispatch(self, item):
                if isinstance(item, Overlay):
                    raise OSError("synthetic")
                await super().dispatch(item)

        peer = Fault()
        h, turn = await self.start(peer)
        turn.content(0, "could not display")
        await until(lambda: bool(h.actions.notes))
        turn.emit(0)
        self.assertIsInstance(await peer.commands.get(), Action)
        self.assertIn("display not sent (OSError)", h.actions.feedback(view(11)))


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_transport_skips_stale_previews_without_crossing_calls_or_generations(self):
        desk = Desktop(SCOPE, protocol=PlanFixture(), options=EXTENDED)
        basis = desk.plan(command(), view(10), GRANT, 0)[0].basis
        for phase in ("commit", "cancel"):
            queue = Channels(Capacity(), desk)

            def add(n, phase, uid=1, generation=0):
                data = dict(source="say", uid=uid, phase=phase, text="",
                            snapshot="" if phase == "cancel" else "字" * n)
                cmd = Overlay(SCOPE, str(n), "caption", json.dumps(data), basis)
                queue.put_nowait((generation, cmd), call_id=str(uid))

            for n in range(1, 100):
                add(n, "preview")
            add(100, phase)
            add(1, "preview", 2)
            add(2, "preview", 2, generation=1)
            lane = queue.overlay
            final = payload((await lane.take())[1])
            self.assertEqual(final["phase"], phase)
            self.assertEqual(final["snapshot"], "字" * 100 if phase == "commit" else "")
            self.assertEqual(queue.qsize(), 2)
            for generation in (0, 1):
                lane.finish()
                self.assertEqual((await lane.take())[0], generation)

    async def test_display_capacity_preserves_clear_and_joins_only_matching_tails(self):
        desk = Desktop(SCOPE, protocol=PlanFixture(), options=EXTENDED)
        queue = Channels(Capacity(displays=2), desk)
        basis = desk.plan(command(), view(10), GRANT, 0)[0].basis

        def add(uid, text):
            cmd = Overlay(SCOPE, uid, "caption", json.dumps({"text": text}), basis)
            queue.put_nowait((0, cmd), call_id=uid)

        queue.put_nowait((0, Overlay(SCOPE, "c", "clear", "{}", basis)))
        add("old", "discard me")
        add("new", "A")
        add("new", "B")
        self.assertEqual(queue.qsize(), 2)
        self.assertEqual((await queue.get())[1].kind, "clear")
        self.assertEqual(payload((await queue.get())[1]), {"text": "AB"})
        for bad in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                Capacity(inputs=bad)

    def test_full_queue_rejects_before_projection(self):
        desk = Desktop(SCOPE, protocol=PlanFixture(), options=EXTENDED)
        f = replace(command(), name="keypair")
        self.assertFalse(desk.plan(f, view(10), GRANT, 0, input_full=True))
        self.assertFalse(desk.accepted(f))
        self.assertFalse(desk.held or desk.pending)
        self.assertFalse(desk.plan(f, view(10), GRANT, 0))

    def test_unknown_partial_reason_counts_and_no_typing_progress(self):
        desk = Desktop(SCOPE, protocol=PlanFixture(), options=EXTENDED)
        for i, status in enumerate(("unknown", "partial")):
            f = replace(command(), name="batch", call_id=str(i))
            act, = desk.plan(f, view(10), GRANT, 0)
            desk.record(Receipt(SCOPE, act.action_id, 0, status, 11, "link interrupted",
                                total=4, confirmed=1, uncertain=1 if i == 0 else 0))
        text = desk.feedback(view(12))
        self.assertIn("unknown (link interrupted, 1/4 operations confirmed, 1 uncertain, 2 not sent)", text)
        self.assertIn("partial (link interrupted, 1/4 operations confirmed, 0 uncertain, 3 not sent)", text)
        self.assertIn("Do not repeat", text)
        act, = desk.plan(replace(command(), name="type", arguments_json=json.dumps({"text": "private text"}), call_id="typing"), view(10), GRANT, 0)
        desk.record(Receipt(SCOPE, act.action_id, 0, "partial", None, "typed 12 chars",
                            total=36, confirmed=12, uncertain=3))
        text = desk.feedback(view(14))
        self.assertIn("Do not repeat the prefix", text)
        for bad in ("12/36", "12 chars", "private text"):
            self.assertNotIn(bad, text)

    def test_device_time_uses_client_clock_and_never_implies_ui_success(self):
        desk = Desktop(SCOPE, protocol=Structured())
        action, = desk.plan(command(), view(10), GRANT, 0)
        desk.record(Receipt(SCOPE, action.action_id, 0, "completed", 150_000_000))
        frame = view(12)
        for capture, expected in ((140_000_000, "10.0 ms after"), (190_000_000, "40.0 ms before")):
            ref = replace(frame.source, captured_ns=capture)
            text = desk.feedback(replace(frame, source=ref))
            self.assertIn(expected + " capture", text)
            self.assertIn("UI may still be updating", text)

    def test_repeat_only_latest_confirmed_result_without_shrinking_device_audit(self):
        for count in (1, 8):
            desk = Desktop(SCOPE, protocol=Structured(), **({} if count == 1 else {"recent_limit": count}))
            for i in range(4):
                act, = desk.plan(replace(command(), call_id=str(i)), view(10), GRANT, 0)
                desk.record(Receipt(SCOPE, act.action_id, 0, "completed", 11))
            pending, = desk.plan(replace(command(), call_id="pending"), view(10), GRANT, 0)
            self.assertEqual(desk.feedback(view(14)).count("click completed"), 4)
            self.assertEqual(desk.feedback(view(15)).count("click completed"), 4)
            desk.acknowledge(desk.version)
            text = desk.feedback(view(16))
            self.assertEqual(text.count("click completed"), min(count, 4))
            self.assertIn("#4 click completed", text)
            self.assertIn("#5 click", text)
            self.assertEqual(len(desk.outcomes), 4)

    def test_completed_after_capture_kept_until_fresh_confirmed_observation(self):
        desk = Desktop(SCOPE, protocol=Structured(), recent_limit=1)
        a, b = [desk.plan(replace(command(), call_id=str(i)), view(10), GRANT, 0)[0]
                for i in range(2)]
        desk.record(Receipt(SCOPE, b.action_id, 0, "completed", 11))
        desk.record(Receipt(SCOPE, a.action_id, 0, "completed", 15))
        text = desk.feedback(view(12))
        self.assertIn("0.0 ms after capture", text)
        self.assertIn("UI may still be updating", text)
        desk.acknowledge(desk.version)
        self.assertIn("#1 click completed", desk.feedback(view(16)))
        desk.acknowledge(desk.version)
        text = desk.feedback(view(17))
        self.assertNotIn("#1 click", text)
        self.assertIn("#2 click", text)
