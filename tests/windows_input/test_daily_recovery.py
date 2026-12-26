"""Synthetic queue pressure, stream loss and button timing. No native APIs."""

import asyncio
from dataclasses import replace
import threading
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from client.input import InputExecutor, Uncertain
from client.input.executor import STREAM_IDLE_NS
from shared.events import Basis, Control
from shared.wire import decode, encode
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame

from .fakes import Device
from .test_stream import FULL, SCREEN, click, packet
from .test_submission import Scenario


def edge(n, key, *, down=False):
    if type(key) is int:
        return replace(packet(n, button=key), name="mousedown" if down else "mouseup")
    return replace(packet(n, chords=[[key]]), name="keydown" if down else "keyup")


class ButtonTiming(Scenario):
    def setUp(self):
        self.attach(Device())

    def test_explicit_and_click_minima_for_each_button(self):
        for button, elapsed in ((1, 0), (2, 13), (3, 50)):
            before = self.clock.ns
            self.run_action("mousedown", button=button)
            self.clock.ns += elapsed * 1_000_000
            self.run_action("mouseup", button=button)
            self.assertEqual(self.clock.ns - before, max(elapsed, 36) * 1_000_000)
            before = self.clock.ns
            self.run_action("click", button=button)
            self.assertEqual(self.clock.ns - before, 35_000_000)
            self.run_action("click", button=button, repeat=2)
            self.assertEqual(self.clock.ns - before, (3 * 35 + 12) * 1_000_000)

    def test_second_button_does_not_inherit_first_drag(self):
        self.run_action("mousedown", button=1)
        self.run_action("mousemove", x=10, y=30)
        self.run_action("mousedown", button=2)
        before = self.clock.ns
        self.run_action("mouseup", button=2)
        self.assertEqual(self.clock.ns - before, 36_000_000)
        self.run_action("mouseup", button=1)
        self.assertEqual(self.clock.ns - before, 36_000_000)

    def test_cleanup_skips_minimum_after_revoke(self):
        self.run_action("mousedown", button=1)
        self.clock.stop()
        self.runner.release()
        self.assertEqual(self.clock.ns, 0)
        self.assertEqual(self.device.events[-1], (0, ("up", 1)))


class Blocked(Device):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.resume = threading.Event()

    def down(self, key):
        super().down(key)
        if key == "z":
            self.entered.set()
            if not self.resume.wait(5):
                raise TimeoutError


class Queue(unittest.IsolatedAsyncioTestCase):
    def make(self, device=None, **kw):
        self.device = device or Device()
        kw.setdefault("clock", frame_clock())
        kw.setdefault("manual_priority", True)
        self.ex = InputExecutor(GRANT, self.device, options=FULL, **kw)
        self.ex.bind(frame(10), SCREEN)
        self.addAsyncCleanup(self.ex.aclose)
        if isinstance(self.device, Blocked):
            self.addCleanup(self.device.resume.set)
        self.results = self.ex.receipts()

    def send(self, item):
        self.ex.submit(decode(encode(item)))

    async def read(self, number, status="completed"):
        result = await asyncio.wait_for(anext(self.results), 3)
        self.assertEqual((result.action_id, result.status), (f"op/{number}", status), result)
        return result

    async def wait_for_prefix(self):
        async with asyncio.timeout(2):
            while self.ex._queue.pending_bytes or not self.device.events:
                await asyncio.sleep(.001)

    async def backlog(self, count, keys=("Left",), *, device=None, **kw):
        self.make(device or Blocked(), **kw)
        for n, key in enumerate(keys, 1):
            self.send(edge(n, key, down=True))
            await self.read(n)
        n = len(keys)
        for i in range(count):
            n += 1
            self.send(replace(packet(n, chords=[["z"]]), name="key"))
        if count:
            self.assertTrue(await asyncio.to_thread(self.device.entered.wait, 2))
        return n

    async def test_observation_age_never_prevents_owned_release(self):
        now = 60_000_000_010
        self.make(clock=lambda: now, frame_age_s=60)
        self.send(edge(1, "Left", down=True))
        await self.read(1)
        now += 1
        self.send(click(2))
        rejected = await self.read(2, "not_sent")
        self.assertIn("expired", rejected.reason)
        self.send(edge(3, "Left"))
        await self.read(3)
        self.assertFalse(self.ex.held)

    async def test_queue_age_is_checked_again_after_device_stall(self):
        now = 10
        self.make(Blocked(), clock=lambda: now, frame_age_s=60)
        self.send(edge(1, "z", down=True))
        self.assertTrue(await asyncio.to_thread(self.device.entered.wait, 2))
        self.send(click(2))
        now += 61_000_000_000
        self.device.resume.set()
        await self.read(1)
        self.assertEqual((await self.read(2, "not_sent")).reason, "observation expired")
        self.assertNotIn(("down", 1), self.device.events)

    async def test_expiration_during_type_keeps_the_entered_prefix(self):
        now = 10
        class Advancing(Device):
            def text(self, char):
                nonlocal now
                super().text(char)
                now += 121_000_000_000

        self.make(Advancing(), clock=lambda: now)
        self.send(packet(1, text="ab"))
        result = await self.read(1, "partial")
        self.assertEqual(self.device.events, [("text", "a")])
        self.assertEqual(result.uncertain, 1)

    async def test_real_default_capacity_at_zero_seven_and_eight_inflight(self):
        for key in ("Left", 1):
            for count in (0, 7, 8):
                with self.subTest(key=key, count=count):
                    n = await self.backlog(count, (key,))
                    self.send(edge(n+1, key))
                    if count:
                        self.assertEqual(len(self.ex._queue.active), count+1)
                    self.device.resume.set()
                    for number in range(2, n+2):
                        await self.read(number)
                    self.assertFalse(self.ex.held)
                    self.assertEqual(self.device.events, [("down", key)] +
                                     [("down", "z"), ("up", "z")] * count + [("up", key)])
                    await self.ex.aclose()

    async def test_distinct_reserves_stay_bounded_and_never_accept_unowned_or_mixed(self):
        n = await self.backlog(8, ("Left", "Up", 1, 2))
        for i, key in enumerate((1, "Left", 2, "Up"), n+1):
            self.send(edge(i, key))
        self.assertEqual(len(self.ex._queue.active), 12)
        for i in range(n+5, n+105):
            self.send(edge(i, 1 if i % 2 else "Right"))
            await self.read(i, "not_sent")
        mixed = [{"name": "mouseup", "arguments": {"button": 1}},
                 {"name": "click", "arguments": {"button": 2}}]
        self.send(replace(packet(n+105, steps=mixed), name="sequence"))
        await self.read(n+105, "not_sent")
        self.assertEqual(len(self.ex._queue.active), 12)
        self.device.resume.set()
        for number in range(5, n+5):
            await self.read(number)
        self.assertEqual(self.device.events[-4:], [("up", k) for k in (1, "Left", 2, "Up")])
        self.assertFalse(self.ex.held)

    async def test_reserved_release_runs_after_drag_motion_in_original_order(self):
        self.make()
        self.send(edge(1, 1, down=True))
        await self.read(1)
        self.send(packet(2, "begin", text="x"))
        await self.wait_for_prefix()
        for i in range(3, 10):
            self.send(replace(packet(i, x=i*10, y=i*10), name="mousemove"))
        self.send(edge(10, 1))
        self.send(packet(2, "commit", 1))
        for i in range(2, 11):
            await self.read(i)
        self.assertEqual(self.device.events[-2:], [("move", 90, 90), ("up", 1)])
        self.assertFalse(self.ex.held)

    async def test_not_sent_can_retry_with_new_id_after_confirmed_down(self):
        n = await self.backlog(1, capacity=1)
        self.send(edge(n+1, "Right"))
        await self.read(n+1, "not_sent")
        self.device.resume.set()
        await self.read(n)
        self.send(edge(n+2, "Right", down=True))
        await self.read(n+2)
        self.send(edge(n+1, "Right"))
        await self.read(n+1, "not_sent")
        self.send(edge(n+3, "Right"))
        await self.read(n+3)
        self.assertEqual(self.device.events.count(("up", "Right")), 1)

    async def test_unbound_release_can_retry_with_registered_basis_and_new_id(self):
        self.make()
        self.send(edge(1, "Left", down=True))
        await self.read(1)
        unbound = replace(edge(2, "Left"), basis=Basis("request", 0, frame(9)))
        self.send(unbound)
        await self.read(2, "not_sent")
        self.send(unbound)
        await self.read(2, "not_sent")
        self.assertIn("Left", self.ex.held)
        self.send(edge(3, "Left"))
        await self.read(3)
        self.assertEqual(self.device.events, [("down", "Left"), ("up", "Left")])

    async def test_manual_pause_and_revoke_cancel_queue_cleanup_once(self):
        for kind in ("manual", "pause", "revoke"):
            with self.subTest(kind=kind):
                n = await self.backlog(8, ("Left", 1))
                self.send(edge(n+1, 1))
                self.send(edge(n+2, "Left"))
                self.ex.stop(Control(SCOPE, 0 if kind == "manual" else 1, kind, 20))
                self.device.resume.set()
                await self.ex.aclose()
                outcomes = {r.action_id: r.status async for r in self.results}
                self.assertEqual(outcomes[f"op/{n+1}"], "cancelled")
                self.assertEqual(outcomes[f"op/{n+2}"], "cancelled")
                self.assertEqual(self.device.events.count(("up", "Left")), 1)
                self.assertEqual(self.device.events.count(("up", 1)), 1)
                self.assertFalse(self.ex.held)

    async def test_uncertain_release_never_retried_or_claimed_complete(self):
        class Unknown(Blocked):
            def up(self, key):
                super().up(key)
                if key == "Left":
                    raise Uncertain

        n = await self.backlog(1, device=Unknown(), capacity=1)
        self.send(edge(n+1, "Left"))
        self.device.resume.set()
        await self.read(n)
        await self.read(n+1, "unknown")
        await self.ex.aclose()
        self.assertTrue(self.ex.cleanup_failed)
        self.assertEqual(self.device.events.count(("up", "Left")), 1)

    async def test_lost_tail_default_deadline_with_live_video_and_replays(self):
        self.assertEqual(STREAM_IDLE_NS, 12_000_000_000)
        self.make()
        begin = packet(1, "begin", text="abc")
        started = perf_counter_ns()
        self.send(begin)
        await self.wait_for_prefix()
        self.send(click(2))
        self.send(replace(click(3), basis=Basis("independent", 0, frame(10))))
        async with asyncio.timeout(20):
            for seq in range(11, 35):
                if perf_counter_ns() - started >= 11_000_000_000:
                    break
                self.ex.bind(frame(seq), SCREEN)
                self.send(begin)
                await asyncio.sleep(.45)
            results = {r.action_id: r for r in [await anext(self.results) for _ in range(3)]}
        first = results["op/1"]
        self.assertGreaterEqual(first.ended_ns - started, STREAM_IDLE_NS)
        self.assertEqual((first.status, first.confirmed, first.uncertain), ("partial", 0, 1))
        self.assertIn("timed out", first.reason)
        self.assertEqual(results["op/2"].status, "cancelled")
        self.assertEqual(results["op/3"].status, "completed")
        self.assertEqual(self.device.events, [("text", c) for c in "abc"] + [("down", 1), ("up", 1)])

    async def test_action_deadline_wakes_an_idle_lane_without_another_packet(self):
        self.make(action_lifetime_s=1)
        self.send(packet(1, "begin", text="A"))
        await self.wait_for_prefix()
        # No commit or new packet to wake the worker. The idle budget is twelve seconds.
        result = await self.read(1, "partial")
        self.assertEqual(result.reason, "input stopped")
        self.assertEqual(self.device.events, [("text", "A")])
        self.send(packet(1, "commit", 1, "late"))
        await self.read(1, "unknown")
        self.assertEqual(self.device.events, [("text", "A")])

    async def test_idle_expiration_keeps_release_and_blocks_late_request_even_after_eviction(self):
        self.make(recent_capacity=1)
        self.send(edge(1, "Left", down=True))
        await self.read(1)
        with patch("client.input.executor.STREAM_IDLE_NS", 100_000_000):
            self.send(packet(2, "begin", text="x"))
            self.send(edge(3, "Left"))
            await self.read(2, "partial")
            await self.read(3)
        self.assertFalse(self.ex.held)
        self.send(packet(2, "commit", 1, "late"))
        await self.read(2, "unknown")
        self.ex.bind(frame(11), SCREEN)
        self.send(replace(click(4), basis=Basis("request", 2, frame(11))))
        await self.read(4, "not_sent")
        self.ex.stop(Control(SCOPE, 0, "manual", 12))
        self.ex.stop(Control(SCOPE, 0, "handoff", 13))
        self.ex.bind(frame(14), SCREEN)
        self.send(click(5, seq=14))
        await self.read(5, "not_sent")
        self.ex.stop(Control(SCOPE, 1, "cancel"))
        self.assertFalse(self.ex._queue.timed_out)
        self.send(replace(click(6, seq=14), generation=1))
        await self.read(6)
        self.assertEqual(self.device.events, [("down", "Left"), ("text", "x"), ("up", "Left"),
                                              ("down", 1), ("up", 1)])

    async def test_valid_append_resets_idle_deadline_and_local_delay_is_not_silence(self):
        self.make()
        with patch("client.input.executor.STREAM_IDLE_NS", 250_000_000):
            self.send(packet(1, "begin", text="abcd", delay_ms=100))
            await self.wait_for_prefix()
            await asyncio.sleep(.15)
            self.send(packet(1, "append", 4, "e", delay_ms=100))
            await self.wait_for_prefix()
            await asyncio.sleep(.15)
            self.send(packet(1, "commit", 5))
            await self.read(1)
        self.assertEqual(self.device.events, [("text", c) for c in "abcde"])

    async def test_no_timeout_when_locally_revoked(self):
        self.make()
        self.send(packet(1, "begin", text="x"))
        await self.wait_for_prefix()
        self.ex.stop(Control(SCOPE, 0, "revoke"))
        result = await self.read(1, "partial")
        self.assertIn("stopped", result.reason)
        self.assertFalse(self.ex._queue.timed_out)
