"""E09 and T02 on synthetic buffers, a simulated editor and simulated Win32 calls."""

import asyncio
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from client.input import InputExecutor, InputObservation, Uncertain
from client.input.observations import Observations
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.clipboard import UNICODETEXT
from shared.events import Action, Basis, Control
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame
from .test_paste import Browser, SNAPSHOT
from .test_stream import FULL, SCREEN, packet
from .test_submission import Race


class Editor(Browser):
    """Own synthetic app state. API returns and a changed app buffer are independent."""

    def __init__(self, consume=True):
        super().__init__("Edit")
        self.consume = consume
        self.chunks = []
        self.after_paste = None

    def paste_message(self, focus, *, permit):
        permit()
        self.pastes.append(focus)
        if self.consume:
            body = self.board.result()[UNICODETEXT]
            self.chunks.append(body[:-2].decode("utf-16-le"))
        if self.after_paste:
            self.after_paste()


def action(n, name, **args):
    return Action(f"op/{n}", 0, Basis("request", 0, frame(10)), name, json.dumps(args))


def typing(n, text, **kwargs):
    return packet(n, text=text, allow_paste=True, delay_ms=0, **kwargs)


class Exercise(unittest.IsolatedAsyncioTestCase):
    def make(self, api=None, *, observer=True):
        self.log = []
        self.api = api or Browser()
        observe = self.log.append if observer is True else observer
        self.ex = InputExecutor(GRANT, WindowsDevice(api=self.api), clock=frame_clock(), manual_priority=True,
                                options=replace(FULL, paste_threshold=32), observe=observe)
        self.addAsyncCleanup(self.ex.aclose)
        self.ex.bind(frame(10), SCREEN)
        self.results = self.ex.receipts()

    async def execute(self, item, status="completed"):
        self.ex.submit(item)
        result = await asyncio.wait_for(anext(self.results), 2)
        self.assertEqual((result.action_id, result.status), (item.action_id, status))
        return result

    def events(self, n, stage="submit"):
        return [e for e in self.log if e.action.action_id == f"op/{n}" and e.stage == stage]


class Backlog(Exercise):
    async def test_long_backlog_multiple_exact_pastes_and_original_clipboard(self):
        self.make(Editor())
        text = "a" * 2047 + "\r\n" + "甲😀" * 1800
        result = await self.execute(typing(1, text))
        self.assertEqual((result.total, result.confirmed), (1, 1))
        self.assertEqual(self.api.board.result(), SNAPSHOT)
        self.assertEqual("".join(self.api.chunks), text)
        self.assertEqual([len(s) for s in self.api.chunks], [2047, 2048, 1554])
        self.assertTrue(self.api.chunks[1].startswith("\r\n"))
        self.assertEqual(len(self.events(1)), 3)
        for event in self.events(1):
            self.assertEqual((event.operation, event.requested, event.accepted, event.status),
                             ("paste_message", 1, None, "returned"))

    async def test_same_stream_batches_short_tail_is_never_repeated(self):
        self.make(Editor())
        self.ex.submit(typing(1, "头", phase="begin"))
        async with asyncio.timeout(2):
            while not self.api.sent:
                await asyncio.sleep(.001)
        self.ex.submit(typing(1, "字" * 4096 + "尾", phase="append", index=1))
        await self.execute(packet(1, "commit", 4098))
        self.assertEqual(self.api.chunks, ["字" * 2048] * 2)
        self.assertEqual([p[0].key.scan for p in self.api.sent], [ord("头"), ord("尾")])
        self.assertEqual(self.api.board.result(), SNAPSHOT)
        self.assertEqual(len(self.events(1, "finished")), 1)

    async def test_revoke_or_focus_switch_after_first_batch_never_submits_remainder(self):
        for mode in ("manual", "revoke", "focus"):
            with self.subTest(mode=mode):
                self.make(Editor())

                def interrupt():
                    if mode == "focus":
                        self.api.current = (10, 11, 12, 15, None)
                    else:
                        self.ex.stop(Control(SCOPE, 0, mode, 11))

                self.api.after_paste = interrupt
                result = await self.execute(typing(1, "a" * 64000), "partial")
                self.assertEqual((result.confirmed, result.uncertain), (0, 1))
                self.assertEqual(self.api.chunks, ["a" * 2048])
                self.assertFalse(self.api.sent)
                self.assertEqual(self.api.board.result(), SNAPSHOT)
                await self.ex.aclose()

    async def test_unknown_second_paste_no_retry_or_unicode_replay(self):
        self.make(Editor())

        def timeout():
            if len(self.api.pastes) == 2:
                raise Uncertain("private device detail")

        self.api.after_paste = timeout
        item = typing(1, "a" * 8192)
        await self.execute(item, "unknown")
        await self.execute(item, "unknown")
        self.assertEqual([len(x) for x in self.api.chunks], [2048, 2048])
        self.assertFalse(self.api.sent)
        self.assertEqual(self.api.board.result(), SNAPSHOT)
        self.assertEqual([e.accepted for e in self.events(1)], [None, None])
        self.assertEqual(len(self.events(1, "finished")), 1)
        self.assertNotIn("private device", repr(self.log))

    async def test_user_copy_during_paste_wins_over_restore_and_later_batches(self):
        self.make(Editor())
        fresh = {UNICODETEXT: b"x\0\0\0"}

        def copy():
            board = self.api.board
            board.writer = 77
            board.seq += 1
            board.load(fresh)

        self.api.after_paste = copy
        await self.execute(typing(1, "a" * 8192), "unknown")
        self.assertEqual(self.api.board.result(), fresh)
        self.assertEqual(len(self.api.pastes), 1)
        self.assertFalse(self.api.sent)

    async def test_unavailable_second_batch_falls_back_only_for_its_suffix(self):
        self.make(Editor())
        self.api.after_paste = lambda: setattr(self.api, "name", "ConsoleWindowClass")
        await self.execute(typing(1, "a" * 2048 + "b" * 40))
        self.assertEqual(self.api.chunks, ["a" * 2048])
        self.assertEqual([p[0].key.scan for p in self.api.sent], [ord("b")] * 40)

    async def test_switch_off_short_and_explicit_delay_skip_clipboard(self):
        self.make(Editor())
        for item in (packet(1, text="x" * 33, delay_ms=0), typing(2, "a" * 31),
                     packet(3, text="z" * 32, delay_ms=3, allow_paste=True)):
            await self.execute(item)
        self.assertEqual(len(self.api.sent), 96)
        self.assertFalse(self.api.board.reads)
        self.assertFalse(self.api.pastes)
        await self.execute(typing(4, "a" * 32))
        self.assertEqual(len(self.api.pastes), 1)


class PointerArrival(Exercise):
    async def test_delayed_readback_completes_composite_exactly_once(self):
        # Native.send returns the accepted count. The cursor is still at its old position.
        self.make(Race())
        await self.execute(action(1, "sequence", steps=[
            dict(name="mousemove", arguments=dict(x=260, y=340)),
            dict(name="click", arguments=dict(button=1))]))
        self.assertEqual(self.api.pointer, (0, 0))
        self.assertEqual([e.operation for e in self.events(1)],
                         ["mouse_move", "mouse_down", "mouse_up"])
        self.assertEqual([[p.mouse.flags & 7 for p in batch] for batch in self.api.sent],
                         [[1], [2], [4]])
        self.assertEqual([e.accepted for e in self.events(1)[1:]], [1, 1])

    async def test_full_desktop_move_does_not_read_back_or_retry(self):
        self.make(Race())
        with patch.object(self.api, "cursor", side_effect=AssertionError) as cursor:
            await self.execute(action(1, "mousemove", x=91, y=203))
            cursor.assert_not_called()
        self.assertEqual(len(self.api.sent), 1)

    async def test_rejected_move_cannot_click(self):
        self.make(Race())
        self.api.counts = [0]
        await self.execute(action(1, "click", x=251, y=300), "failed")
        self.assertEqual([(e.operation, e.accepted) for e in self.events(1)], [("mouse_move", 0)])

    async def test_pause_after_accepted_move_still_prevents_button(self):
        self.make(Race())
        self.api.after = lambda: self.ex.stop(Control(SCOPE, 1, "pause"))
        await self.execute(action(1, "click", x=251, y=300), "partial")
        self.assertEqual([e.operation for e in self.events(1)], ["mouse_move"])

    async def test_layout_change_after_accepted_move_still_prevents_button(self):
        self.make(Race())
        self.api.after = lambda: setattr(self.api, "screen_rects", ((0, 0, 640, 768),))
        await self.execute(action(1, "click", x=251, y=300), "partial")
        self.assertEqual([e.operation for e in self.events(1)], ["mouse_move"])


class Diagnostics(Exercise):
    async def test_immediate_join_still_delivers_last_release_before_close_returns(self):
        self.make()
        await self.execute(action(1, "keydown", chords=[["Left"]]))

        async def already_joined(join, timeout):
            # Simulate a pool result available before the event loop resumes.
            self.assertGreater(timeout, 0)
            join(timeout=timeout)

        with patch("client.input.executor.asyncio.to_thread", already_joined):
            await self.ex.aclose()
        self.assertEqual([e.operation for e in self.events(1)], ["key_down", "cleanup"])
        self.assertFalse(self.ex.held)

    async def test_categories_counts_identifiers_and_no_payload(self):
        self.make()
        for i, keys in enumerate((["Right"], ["space"], ["Control_L", "c"]), 1):
            await self.execute(action(i, "key", chords=[keys]))
        await self.execute(action(4, "click", button=3))
        await self.execute(action(5, "type", text="PRIVATE😀", delay_ms=0))
        self.assertEqual([self.events(i, "queued")[0].category for i in range(1, 6)],
                         ["direction", "space", "chord", "button", "text"])
        for n in range(1, 6):
            events = [e for e in self.log if e.action.action_id == f"op/{n}"]
            self.assertEqual([e.stage for e in events[:2]], ["queued", "running"])
            self.assertEqual(events[-1].stage, "finished")
            self.assertEqual(events[-1].status, "completed")
            for event in events:
                self.assertIsInstance(event, InputObservation)
                self.assertEqual((event.action.arguments_json, event.action.offset), ("{}", 0))
                self.assertEqual(event.action.basis, Basis("request", 0, frame(10)))
                self.assertLessEqual(event.started_ns, event.ended_ns)
                self.assertLessEqual(events[0].started_ns, event.started_ns)
                self.assertLessEqual(event.ended_ns, events[-1].ended_ns)
        self.assertEqual([e.operation for e in self.events(1)], ["key_down", "key_up"])
        self.assertEqual([e.requested for e in self.events(5)], [2] * 7 + [4])
        self.assertEqual([e.accepted for e in self.events(5)], [2] * 7 + [4])
        for payload in ("PRIVATE", "😀", "Right", "Control_L", "chords", "button=3"):
            self.assertNotIn(payload, repr(self.log))

    async def test_cleanup_uses_original_hold_id_normal_up_uses_current_id(self):
        self.make()
        await self.execute(action(1, "keydown", chords=[["Up"]]))
        await self.execute(action(2, "keyup", chords=[["Up"]]))
        await self.execute(action(3, "keydown", chords=[["Left"]]))
        await self.execute(action(4, "mousedown", button=1))
        self.ex.stop(Control(SCOPE, 0, "manual", 50))
        await self.ex.aclose()
        self.assertEqual([e.operation for e in self.events(1)], ["key_down"])
        self.assertEqual([e.operation for e in self.events(2)], ["key_up"])
        self.assertEqual([e.operation for e in self.events(3)], ["key_down", "cleanup"])
        self.assertEqual([e.operation for e in self.events(4)], ["mouse_down", "cleanup"])

    async def test_unsubmitted_input_does_not_create_system_acceptance(self):
        self.make(Race())
        self.api.before = lambda: self.ex.stop(Control(SCOPE, 0, "manual", 11))
        await self.execute(action(1, "key", chords=[["b"]]), "cancelled")
        event, = self.events(1)
        self.assertEqual((event.status, event.requested, event.accepted), ("not_sent", 0, 0))
        self.assertFalse(self.api.sent)
        self.assertEqual(event.reason, "authority")
        await self.execute(action(2, "hidden-text", text="secret"), "not_sent")
        self.assertEqual(self.events(2), [])
        self.assertEqual(self.events(2, "finished")[0].reason, "authority")
        self.assertNotIn("hidden-text", repr(self.log))
        self.assertNotIn("secret", repr(self.log))

    async def test_changed_focus_is_distinct_from_revoked_authority(self):
        self.make(Race())
        self.api.before = lambda: setattr(self.api, "current", (10, 11, 12, 17, None))
        await self.execute(action(1, "type", text="a"), "cancelled")
        self.assertEqual(self.events(1)[0].reason, "target_changed")
        self.assertEqual(self.events(1, "finished")[0].reason, "target_changed")
        self.assertFalse(self.api.sent)

    async def test_system_partial_cleanup_zero_and_unknown(self):
        self.make()
        self.api.counts = [2, 2]
        await self.execute(typing(1, "x" * 32), "unknown")
        dispatch, cleanup = self.events(1)
        self.assertEqual((dispatch.operation, dispatch.requested, dispatch.accepted),
                         ("paste_shortcut", 4, 2))
        self.assertEqual((dispatch.status, dispatch.reason), ("partial", "short_write"))
        self.assertEqual((cleanup.operation, cleanup.requested, cleanup.accepted),
                         ("cleanup", 2, 2))
        self.api.counts = [0]
        await self.execute(action(2, "type", text="a"), "failed")
        rejected, = self.events(2)
        self.assertEqual((rejected.reason, rejected.requested, rejected.accepted),
                         ("os_rejected", 2, 0))

    async def test_successful_system_return_is_not_application_evidence(self):
        self.make(Editor(consume=False))
        await self.execute(typing(1, "a" * 32))
        event, = self.events(1)
        self.assertEqual((event.status, event.accepted), ("returned", None))
        self.assertEqual(self.api.chunks, [])

    async def test_physical_input_never_appears_in_assistant_diagnostics(self):
        self.make()
        self.api.physical = {65, 91}
        self.ex.stop(Control(SCOPE, 0, "manual", 8))
        self.ex.stop(Control(SCOPE, 0, "handoff", 9))
        self.assertEqual(self.log, [])
        await self.execute(action(1, "click", button=1), "failed")
        self.assertEqual(self.events(1), [])
        self.assertEqual(self.events(1, "finished")[0].reason, "system_busy")

    async def test_disabled_or_faulting_observer_does_not_change_submission(self):
        def fail(event):
            raise RuntimeError("diagnostics offline")

        for callback in (None, fail):
            self.make(observer=callback)
            await self.execute(action(1, "click", button=1))
            await self.ex.aclose()
            self.assertEqual([len(batch) for batch in self.api.sent], [1, 1])
            self.assertEqual(self.ex.observation_errors, 0 if callback is None else 5)
            self.assertEqual(self.ex.observation_drops, 0)


class Bounded(unittest.TestCase):
    def test_nonconsuming_loop_has_bounded_pending_delivery(self):
        class Paused:
            def __init__(self):
                self.entries = []

            def call_soon_threadsafe(self, fn, event):
                self.entries.append((fn, event))

        loop = Paused()
        output = []
        observations = Observations(loop, output.append)
        item = action(1, "click", button=2)
        for i in range(1000):
            observations.lifecycle(item, [], "queued", i)
        self.assertEqual(len(loop.entries), 256)
        self.assertEqual(observations.dropped, 744)
        for fn, event in loop.entries:
            fn(event)
        observations.lifecycle(item, [], "running", 1001)
        self.assertEqual(len(loop.entries), 257)
