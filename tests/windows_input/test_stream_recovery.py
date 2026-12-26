"""A07. Identical user intent with split, complete and late transport tails."""

from dataclasses import replace
import unittest

from client.input import Refused, Uncertain
from shared.events import Control
from tests.server.fakes import SCOPE
from .fakes import Device
from .test_daily_recovery import edge
from .test_stream import packet
from . import test_stream


def following(n, *steps, text=""):
    rows = [("type", {"text": text}), *steps]
    payload = [dict(name=name, arguments=args) for name, args in rows]
    return replace(packet(n, "commit", 1, steps=payload), name="sequence")


UP = "keyup", {"chords": [["Control_L"]]}
ENTER = "key", {"chords": [["Return"]]}


class RejectB(Device):
    def text(self, char):
        if char == "b":
            raise Refused
        super().text(char)


class Recovery(unittest.IsolatedAsyncioTestCase):
    make = test_stream.Streams.make
    read = test_stream.Streams.read
    until = test_stream.Streams.until

    async def test_stream_suffix_is_submitted_once_and_counts_the_prefix_once(self):
        from client.input.scheduler import Scheduler
        from unittest.mock import patch
        calls = []
        submit = Scheduler.submit

        def dispatch(scheduler, work):
            calls.append((work.job.action.action_id, tuple(s.name for s in work.program)))
            return submit(scheduler, work)

        with patch.object(Scheduler, "submit", dispatch):
            ex = self.make()
            ex.submit(packet(1, "begin", text="a"))
            await self.until(lambda: not ex._queue.pending_bytes)
            self.assertEqual(calls, [])
            tail = following(1, ENTER, text="b")
            ex.submit(tail)
            result = await self.read(1)
            self.assertEqual((result.total, result.confirmed, result.uncertain), (2, 2, 0))
            ex.submit(tail)
            self.assertEqual(await self.read(1), result)
            self.assertEqual(calls, [("op/1", ("key",))])
            self.assertEqual(self.device.events,
                             [("text", "a"), ("text", "b"), ("down", "Return"), ("up", "Return")])
            self.assertFalse(ex._queue.active or ex._queue.pending_bytes)

    async def test_typing_refusal_before_release_whole_and_split(self):
        for split in (False, True):
            with self.subTest(split=split):
                ex = self.make(RejectB())
                ex.submit(edge(1, "Control_L", down=True))
                await self.read(1)
                if split:
                    ex.submit(packet(2, "begin", text="a"))
                    await self.until(lambda: not ex._queue.pending_bytes)
                    ex.submit(following(2, UP, text="b"))
                else:
                    ex.submit(replace(following(2, UP, text="ab"), phase="single", offset=0))
                result = await self.read(2, "partial")
                self.assertEqual((result.total, result.confirmed, result.uncertain), (2, 0, 1))
                self.assertTrue(result.holds_cleared)
                self.assertFalse(ex.held)
                ex.submit(replace(packet(3, chords=[["s"]]), name="key"))
                await self.read(3)
                self.assertEqual(self.device.events, [("down", "Control_L"), ("text", "a"),
                                                       ("up", "Control_L"), ("down", "s"), ("up", "s")])
                await ex.aclose()

    async def test_early_failure_cleans_owned_holds_and_cannot_revive_commit(self):
        ex = self.make(RejectB())
        for n, key in enumerate(("Control_L", 1), 1):
            ex.submit(edge(n, key, down=True))
            await self.read(n)
        ex.submit(packet(3, "begin", text="ab"))
        result = await self.read(3, "partial")
        self.assertTrue(result.all_holds_released)
        self.assertEqual(result.total, 1)
        self.assertFalse(ex.held)
        ex.submit(following(3, UP, ENTER, text="b"))
        await self.read(3, "unknown")
        ex.submit(packet(4, text="s"))
        await self.read(4)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("down", 1),
                                               ("text", "a"), ("up", 1),
                                               ("up", "Control_L"), ("text", "s")])

    async def test_early_ambiguous_cleanup_stops_once(self):
        class Lost(RejectB):
            def up(self, key):
                super().up(key)
                raise Uncertain

        ex = self.make(Lost())
        ex.submit(edge(1, "Control_L", down=True))
        await self.read(1)
        ex.submit(packet(2, "begin", text="b"))
        result = await self.read(2, "unknown")
        self.assertFalse(result.all_holds_released or result.holds_cleared)
        ex.submit(following(2, UP))
        await ex.aclose()
        self.assertTrue(ex.cleanup_failed)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("up", "Control_L")])

    async def test_focus_and_age_rechecked_on_empty_type_and_return(self):
        for change in ("focus", "age", "fresh"):
            with self.subTest(change=change):
                now = 59_000_000_010
                ex = self.make(frame_age_s=60, clock=lambda: now)
                ex.submit(packet(1, "begin", text="a"))
                await self.until(lambda: not ex._queue.pending_bytes)
                self.device.focus = 7 if change == "focus" else self.device.focus
                now = 61_000_000_010 if change == "age" else 60_000_000_010
                ex.submit(following(1, ENTER))
                result = await self.read(1, "completed" if change == "fresh" else "partial")
                self.assertEqual(result.total, 2)
                self.assertEqual(self.device.events, [("text", "a")] + (
                    [("down", "Return"), ("up", "Return")] if change == "fresh" else []))
                await ex.aclose()

    async def test_pause_and_manual_during_clearmodifiers_do_not_restore(self):
        for kind in ("pause", "manual"):
            with self.subTest(kind=kind):
                class Takeover(Device):
                    def text(self, char):
                        super().text(char)
                        ex.stop(Control(SCOPE, 1 if kind == "pause" else 0, kind, 20))
                ex = self.make(Takeover())
                ex.submit(edge(1, "Control_L", down=True))
                await self.read(1)
                ex.submit(packet(2, text="ab", clearmodifiers=True))
                result = await self.read(2, "partial")
                self.assertTrue(result.all_holds_released)
                await ex.aclose()
                self.assertEqual(self.device.events, [("down", "Control_L"),
                                                       ("up", "Control_L"), ("text", "a")])

    async def test_unknown_text_result_is_independent_from_confirmed_release(self):
        class Ambiguous(Device):
            def text(self, char):
                super().text(char)
                raise Uncertain
        ex = self.make(Ambiguous())
        ex.submit(edge(1, "Control_L", down=True))
        await self.read(1)
        ex.submit(packet(2, "begin", text="a"))
        result = await self.read(2, "unknown")
        self.assertTrue(result.all_holds_released)
        self.assertFalse(ex.held or ex.cleanup_failed)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("text", "a"),
                                               ("up", "Control_L")])

    async def test_stale_suffix_reconciles_release_without_typing_or_return(self):
        now = 59_000_000_010
        ex = self.make(frame_age_s=60, clock=lambda: now)
        ex.submit(edge(1, "Control_L", down=True))
        await self.read(1)
        ex.submit(packet(2, "begin", text="a"))
        await self.until(lambda: not ex._queue.pending_bytes)
        now += 2_000_000_000
        ex.submit(following(2, UP, ENTER, text="b"))
        result = await self.read(2, "partial")
        self.assertTrue(result.holds_cleared)
        self.assertEqual(result.total, 3)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("text", "a"),
                                               ("up", "Control_L")])
