"""Logical input queue, fragment replay and video loss. Synthetic devices only."""

import asyncio
from dataclasses import replace
import json
import threading
import unittest

from client.input import InputExecutor, InputOptions, Uncertain
from shared.events import Action, ActionProgress, Basis, Control, Receipt
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame

from .fakes import Device


SCREEN = ((0, 0, 512, 768),)
FULL = InputOptions(timed_keys=True, input_ownership=True, key_holds=True, mouse_holds=True,
                    type_paste=True, paste_threshold=4)


def packet(number, phase="single", index=0, text=None, *, seq=10, **options):
    if text is not None:
        options["text"] = text
    return Action(f"op/{number}", 0, Basis("request", 0, frame(seq)), "type",
                  json.dumps(options, ensure_ascii=False), phase, index)


def click(number, *, seq=10):
    return replace(packet(number, seq=seq, button=1), name="click")


class Slow(Device):
    def __init__(self):
        super().__init__()
        self.accept_paste = True
        self.entered = threading.Event()
        self.resume = threading.Event()

    def text(self, char):
        super().text(char)
        self.entered.set()
        if not self.resume.wait(2):
            raise TimeoutError


class Streams(unittest.IsolatedAsyncioTestCase):
    def make(self, device=None, **kwargs):
        self.device = device or Device()
        kwargs.setdefault("clock", frame_clock())
        kwargs.setdefault("manual_priority", True)
        ex = InputExecutor(GRANT, self.device, options=FULL, **kwargs)
        self.addAsyncCleanup(ex.aclose)
        if isinstance(self.device, Slow):
            self.addCleanup(self.device.resume.set)
        ex.bind(frame(10), SCREEN)
        self.results = ex.receipts()
        return ex

    async def read(self, number, status="completed"):
        result = await asyncio.wait_for(anext(self.results), 2)
        self.assertEqual(result.action_id, f"op/{number}")
        if isinstance(result, ActionProgress):
            self.assertEqual(result.stage, status)
        else:
            self.assertIsInstance(result, Receipt)
            self.assertEqual(result.status, status, result)
        return result

    async def until(self, predicate):
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(0.001)

    async def busy(self, **kwargs):
        ex = self.make(Slow(), **kwargs)
        ex.submit(packet(1, "begin", 0, "甲", allow_paste=True))
        self.assertTrue(await asyncio.to_thread(self.device.entered.wait, 1))
        return ex

    async def test_long_stream_in_one_slot_unicode_duplicate_and_empty_commit(self):
        ex = await self.busy(capacity=1)
        tail = "中文😀a" * 100
        for offset, char in enumerate(tail, 1):
            delta = packet(1, "append", offset, char, allow_paste=True)
            ex.submit(delta)
            ex.submit(delta)
        ex.submit(click(2))
        await self.read(2, "not_sent")
        ex.submit(packet(1, "commit", len(tail) + 1))
        self.device.resume.set()
        result = await self.read(1)
        self.assertEqual((result.total, result.confirmed, result.uncertain), (1, 1, 0))
        self.assertEqual(self.device.events, [("text", "甲"), ("paste", tail)])
        self.assertEqual(ex._queue.pending_bytes, 0)
        self.assertFalse(ex._queue.active)
        self.assertNotIn("中文", repr(ex._queue.history.recent))

    async def test_first_character_before_commit_then_click_and_second_call_fifo(self):
        ex = self.make(report_progress=True)
        ex.submit(packet(1, "begin", text="甲"))
        q1, r1 = await self.read(1, "queued"), await self.read(1, "running")
        self.assertLessEqual(q1.changed_ns, r1.changed_ns)
        await self.until(lambda: bool(self.device.events))
        ex.submit(click(2))
        ex.submit(packet(4, "begin", text="😀"))
        ex.submit(packet(4, "commit", 1))
        await self.read(2, "queued")
        await self.read(4, "queued")
        self.assertEqual(self.device.events, [("text", "甲")])
        ex.submit(packet(1, "commit", 1, "乙"))
        result = await self.read(1)
        self.assertLessEqual(r1.changed_ns, result.ended_ns)
        await self.read(2, "running")
        await self.read(2)
        await self.read(4, "running")
        await self.read(4)
        self.assertEqual(self.device.events, [("text", "甲"), ("text", "乙"),
                                              ("down", 1), ("up", 1), ("text", "😀")])

    async def test_cut_drains_admitted_prefix_and_does_not_block_later_call(self):
        ex = await self.busy()
        ex.submit(packet(1, "append", 1, "乙丙丁戊", allow_paste=True))
        ex.submit(packet(1, "cut", 5))
        ex.submit(click(2))
        self.device.resume.set()
        cut = await self.read(1, "partial")
        self.assertIn("cut", cut.reason)
        self.assertNotIn("乙", cut.reason)
        self.assertEqual((cut.total, cut.confirmed, cut.uncertain), (1, 0, 1))
        await self.read(2)
        self.assertEqual(self.device.events, [("text", "甲"), ("paste", "乙丙丁戊"),
                                              ("down", 1), ("up", 1)])

    async def test_revoke_discards_unconsumed_prefix_and_wakes_worker(self):
        ex = await self.busy()
        ex.submit(packet(1, "append", 1, "切勿输入", allow_paste=True))
        ex.submit(click(2))
        ex.stop(Control(SCOPE, 0, "revoke"))
        self.device.resume.set()
        await ex.aclose()
        await self.read(2, "cancelled")
        await self.read(1, "unknown")
        self.assertEqual(self.device.events, [("text", "甲")])
        self.assertEqual(ex._queue.pending_bytes, 0)

    async def test_pause_manual_and_close_while_waiting_for_append(self):
        for kind in ("manual", "pause", "cancel", "revoke"):
            with self.subTest(kind=kind):
                ex = self.make()
                ex.submit(packet(1, "begin", text="x"))
                await self.until(lambda: ex._queue.pending_bytes == 0)
                ex.stop(Control(SCOPE, 0 if kind == "manual" else 1, kind, 11))
                await self.read(1, "partial")
                await ex.aclose()
                self.assertEqual(self.device.events, [("text", "x")])

    async def test_budget_counts_inflight_utf8_bytes_and_marks_incomplete(self):
        ex = await self.busy(max_pending_bytes=6)
        # The first 3 bytes still count until the device call returns.
        ex.submit(packet(1, "append", 1, "😀", allow_paste=True))
        self.device.resume.set()
        result = await self.read(1, "partial")
        self.assertIn("capacity", result.reason)
        self.assertEqual(self.device.events, [("text", "甲")])
        ex.submit(packet(2, text="😀"))
        await self.read(2)
        self.assertEqual(ex._queue.pending_bytes, 0)

    async def test_offset_conflict_missing_policy_or_foreign_basis_never_replay(self):
        for bad in (packet(1, "append", 2, "x", allow_paste=True),
                    packet(1, "append", 1, "x", allow_paste=True, delay_ms=3),
                    packet(1, "append", 1, "x", allow_paste=True, clearmodifiers=True),
                    packet(1, "append", 1, "x"), packet(1, "commit", 3),
                    packet(1, "append", 1, "x", allow_paste=True, seq=11),
                    packet(1, "cut", 1, "x", allow_paste=True),
                    packet(1, "begin", text="x", allow_paste=True),
                    packet(1, "append", 1)):
            with self.subTest(phase=bad.phase, index=bad.offset):
                ex = await self.busy()
                ex.submit(bad)
                self.device.resume.set()
                await self.read(1, "partial")
                self.assertEqual(self.device.events, [("text", "甲")])
                await ex.aclose()

    async def test_invalid_begin_or_out_of_order_never_starts(self):
        ex = self.make()
        for i, action in enumerate((packet(1, "begin"), packet(2, "begin", 1, "x"),
                                    packet(3, "cut"), packet(4, "append", 0, "x"),
                                    replace(click(5), phase="begin"),
                                    packet(6, "single", 2, "x")), 1):
            ex.submit(action)
            await self.read(i, "not_sent")
        self.assertFalse(self.device.events)

    async def test_type_focus_and_ambiguity_are_stream_local(self):
        ex = self.make()
        ex.submit(packet(1, "begin", text="x"))
        await self.until(lambda: ex._queue.pending_bytes == 0)
        self.device.focus = 2
        ex.submit(packet(1, "commit", 1, "y"))
        await self.read(1, "partial")
        ex.submit(packet(2, "begin", text="z"))
        ex.submit(packet(2, "commit", 1))
        await self.read(2)
        self.assertEqual(self.device.events, [("text", "x"), ("text", "z")])

        class Ambiguous(Device):
            def paste(self, text, guard):
                guard()
                self.events.append(("paste", text))
                raise Uncertain

        ex = self.make(Ambiguous())
        first = packet(1, "begin", text="abcd", allow_paste=True)
        ex.submit(first)
        result = await self.read(1, "unknown")
        ex.submit(first)
        self.assertEqual(await self.read(1, "unknown"), result)
        ex.submit(packet(2, text="!"))
        await self.read(2)
        self.assertEqual(self.device.events, [("paste", "abcd"), ("text", "!")])

    async def test_exact_replay_conflict_retirement_and_skipped_numbers(self):
        ex = self.make(recent_capacity=2)
        first = click(1)
        ex.submit(first)
        result = await self.read(1)
        ex.submit(first)
        self.assertEqual(await self.read(1), result)
        ex.submit(packet(1, text="different"))
        self.assertIn("conflicting", (await self.read(1, "unknown")).reason)
        for i in (8, 13):
            ex.submit(click(i))
            await self.read(i)
        self.assertEqual(len(ex._queue.history.recent), 2)
        for old in (1, 2, 3, 7, 12):
            ex.submit(click(old))
            self.assertIn("unavailable", (await self.read(old, "unknown")).reason)
        self.assertEqual(self.device.events, [("down", 1), ("up", 1)] * 3)

    async def test_invalid_ids_do_not_reserve_an_action_or_reach_the_device(self):
        ex = self.make()
        for label in ("legacy", "op/0", "op/01", "op/-1", "op/10000000000000000000"):
            ex.submit(replace(click(1), action_id=label))
            result = await asyncio.wait_for(anext(self.results), 2)
            self.assertEqual((result.status, result.action_id), ("not_sent", label))
        self.assertEqual(self.device.events, [])
        ex.submit(click(1))
        await self.read(1)

    async def test_retired_boundary_stays_bounded_across_many_completed_calls(self):
        ex = self.make(recent_capacity=7)
        for number in range(1, 1001):
            ex.submit(click(number))
            await self.read(number)
        self.assertEqual(ex._queue.history.latest, 1000)
        self.assertEqual(len(ex._queue.history.recent), 7)
        self.assertEqual(ex._queue.history.size, 7)
        self.assertFalse(ex._queue.active)
        ex.submit(click(1))
        await self.read(1, "unknown")
        self.assertEqual(len(self.device.events), 2000)

    async def test_unknown_continuation_of_full_queue_never_starts_new_action(self):
        ex = await self.busy(capacity=1)
        ex.submit(packet(2, "begin", text="x"))
        await self.read(2, "not_sent")
        ex.submit(packet(1, "commit", 1))
        self.device.resume.set()
        await self.read(1)
        ex.submit(packet(2, "append", 1, text="y"))
        await self.read(2, "unknown")
        ex.submit(packet(3, text="z"))
        await self.read(3)
        self.assertEqual(self.device.events, [("text", "甲"), ("text", "z")])

    async def test_idle_fence_allows_independent_owned_up_and_keeps_original_focus(self):
        ex = self.make(capacity=1)
        ex.submit(replace(packet(1, chords=[["Left"]]), name="keydown"))
        await self.read(1)
        ex.submit(packet(2, "begin", text="a"))
        await self.until(lambda: ex._queue.pending_bytes == 0)
        up = replace(packet(3, chords=[["Left"]]), name="keyup", basis=Basis("stop", 0, frame(10)))
        ex.submit(up)
        await self.read(3)
        self.assertFalse(ex.held)
        self.device.focus = 2
        ex.submit(packet(2, "commit", 1, "b"))
        await self.read(2, "partial")
        self.assertEqual(self.device.events, [("down", "Left"), ("text", "a"), ("up", "Left")])

    async def test_idle_fence_release_does_not_rebind_or_repeat_running_progress(self):
        ex = self.make(report_progress=True)
        ex.submit(replace(packet(1, chords=[["Left"]]), name="keydown"))
        for stage in ("queued", "running", "completed"):
            await self.read(1, stage)
        ex.submit(packet(2, "begin", text="a"))
        await self.read(2, "queued")
        await self.read(2, "running")
        await self.until(lambda: ex._queue.pending_bytes == 0)
        ex.submit(replace(packet(3, chords=[["Left"]]), name="keyup", basis=Basis("stop", 0, frame(10))))
        for stage in ("queued", "running", "completed"):
            await self.read(3, stage)
        ex.submit(packet(2, "commit", 1, "b"))
        await self.read(2)
        self.assertEqual(self.device.events, [("down", "Left"), ("text", "a"),
                                              ("up", "Left"), ("text", "b")])

    async def test_idle_fence_keeps_same_request_and_earlier_click_order(self):
        ex = self.make()
        ex.submit(replace(packet(1, chords=[["Left"]]), name="keydown"))
        await self.read(1)
        ex.submit(packet(2, "begin", text="a"))
        await self.until(lambda: ex._queue.pending_bytes == 0)
        ex.submit(click(3))
        ex.submit(replace(packet(4, chords=[["Left"]]), name="keyup", basis=Basis("stop", 0, frame(10))))
        ex.submit(packet(2, "commit", 1, "b"))
        for n in (2, 3, 4):
            await self.read(n)
        self.assertEqual(self.device.events, [("down", "Left"), ("text", "a"), ("text", "b"),
                                              ("down", 1), ("up", 1), ("up", "Left")])

    async def test_waiting_stream_replay_reports_actual_progress(self):
        ex = self.make(report_progress=True)
        first = packet(1, "begin", text="x")
        ex.submit(first)
        await self.read(1, "queued")
        current = await self.read(1, "running")
        ex.submit(first)
        self.assertEqual(await self.read(1, "running"), current)
        final = packet(1, "commit", 1)
        ex.submit(final)
        original = await self.read(1)
        ex.submit(final)
        self.assertEqual(await self.read(1), original)
        self.assertEqual(self.device.events, [("text", "x")])

    async def test_video_gap_selectively_cancels_old_stream_queue_and_late_frames(self):
        ex = self.make()
        ex.bind(frame(11), SCREEN)
        ex.submit(packet(1, "begin", text="x"))
        await self.until(lambda: ex._queue.pending_bytes == 0)
        ex.submit(click(2))
        ex.submit(click(3, seq=11))
        ex.video_gap(10)
        await self.read(2, "cancelled")
        await self.read(1, "partial")
        await self.read(3)
        self.assertFalse(ex.bind(frame(10), SCREEN))
        ex.submit(click(4))
        await self.read(4, "not_sent")
        ex.submit(click(5, seq=11))
        await self.read(5)
        self.assertEqual(self.device.events,
                         [("text", "x")] + [("down", 1), ("up", 1)] * 2)

    async def test_video_gap_releases_only_old_holds_while_fresh_stream_waits(self):
        ex = self.make()
        ex.bind(frame(11), SCREEN)
        for number, seq, key in ((1, 10, "a"), (2, 11, "b")):
            ex.submit(replace(packet(number, seq=seq, chords=[[key]]), name="keydown"))
            await self.read(number)
        ex.submit(packet(3, "begin", seq=11, text="x"))
        await self.until(lambda: ex._queue.pending_bytes == 0)
        ex.video_gap(10)
        await self.until(lambda: ex.held == {"b"})
        ex.submit(packet(3, "commit", 1, "y", seq=11))
        await self.read(3)
        self.assertEqual(self.device.events, [("down", "a"), ("down", "b"),
                                              ("text", "x"), ("up", "a"), ("text", "y")])
        ex.video_gap(11)
        await self.until(lambda: not ex.held)

    async def test_pinned_stream_survives_ordinary_frame_eviction(self):
        ex = self.make(frame_capacity=1)
        ex.submit(packet(1, "begin", text="x"))
        ex.bind(frame(11), SCREEN)
        ex.submit(packet(1, "commit", 1, "y"))
        await self.read(1)
        ex.submit(packet(2, text="z"))
        await self.read(2, "not_sent")
        self.assertEqual(self.device.events, [("text", "x"), ("text", "y")])
