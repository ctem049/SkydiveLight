"""Drive the client through the real server decoder and synthetic device events."""

import asyncio
from dataclasses import replace
import json
import threading
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from client.input import InputExecutor, InputOptions, Refused, Uncertain
from server.actions.desktop import Desktop
from server.actions.protocol import Route, Prefix
from shared.actions import Operation
from shared.actions.keys import DESKTOP_KEYS
from shared.actions.keys import allowed_keys
from shared.events import Action, Basis, Control
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame, view
from tests.server.test_actions import command, dispatch
from tests.server.test_live import EXTENDED
from .fakes import BASIC_INPUT, Device


SCREEN = ((-512, -200, 0, 568),)
FULL = InputOptions(timeline=False, game_mode=False, type_paste=False)


def down(key):
    return Operation("keydown", {"chords": [[key]]})


def up(key):
    return Operation("keyup", {"chords": [[key]]})


def press(key, **options):
    return Operation("key", dict(chords=[[key]], **options))


def mouse_down(button):
    return Operation("mousedown", {"button": button})


def mouse_up(button):
    return Operation("mouseup", {"button": button})


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.counter = 0
        self.desktop = Desktop(SCOPE, options=EXTENDED)

    def make(self, device=None, *, options=FULL, grant=GRANT, **kwargs):
        self.device = device or Device()
        kwargs.setdefault("clock", frame_clock())
        kwargs.setdefault("manual_priority", True)
        self.ex = InputExecutor(grant, self.device, options=options, **kwargs)
        self.addAsyncCleanup(self.ex.aclose)
        self.ex.bind(frame(10, grant.scope), SCREEN)
        self.results = self.ex.receipts()
        return self.ex

    def raw(self, name="type", args=None, *, seq=10, generation=0):
        self.counter += 1
        if args is None:
            args = {"text": "x"}
        return Action(f"op/{self.counter}", generation, Basis("req", 0, frame(seq)), name,
                      json.dumps(args, ensure_ascii=False))

    def plan(self, *steps):
        self.counter += 1
        event = replace(command(""), name="timeline", call_id=str(self.counter))
        route = Route(event, operations=steps, prefix=Prefix())
        action, = self.desktop.plan(route, view(10), GRANT, 0)
        return replace(action, action_id=f"op/{self.counter}")

    async def result(self, expected="completed"):
        result = await asyncio.wait_for(anext(self.results), 2)
        self.assertEqual(result.status, expected, result)
        self.desktop.record(result)
        return result

    async def send(self, action, status="completed"):
        self.ex.submit(action)
        result = await self.result(status)
        self.assertEqual(result.action_id, action.action_id)
        return result

    async def test_authority_is_rechecked_after_parse_before_enqueue(self):
        from client.input import executor
        self.make()
        original = executor.decode

        def revoke_generation(*args):
            result = original(*args)
            self.ex.stop(Control(SCOPE, 1, "cancel"))
            return result

        with patch.object(executor, "decode", side_effect=revoke_generation):
            refused = await self.send(self.raw(), "not_sent")
        self.assertEqual(refused.reason, "input stopped")
        self.assertFalse(self.device.events)
        await self.send(self.raw(generation=1))
        self.assertEqual(self.device.events, [("text", "x")])

    async def test_boolean_identity_cannot_alias_generation_or_revision_zero(self):
        self.make()
        packet = self.raw()
        for bad in (replace(packet, generation=False),
                    replace(self.raw(), basis=replace(packet.basis, revision=False))):
            result = await self.send(bad, "not_sent")
            self.assertEqual(result.reason, "unauthorized or unbound frame")
        self.assertFalse(self.device.events)

    async def test_unknown_pointer_flags_are_rejected(self):
        self.make()
        for name in ("mousemove", "click"):
            await self.send(self.raw(name, dict(x=2, y=3, sync=True)), "not_sent")
        self.assertFalse(self.device.events)

    async def test_cross_turn_hold_move_drag_and_release(self):
        self.make()
        await self.send(self.plan(down("Control_L"), mouse_down(1)))
        self.assertEqual(self.ex.held, {"Control_L", 1})
        await self.send(self.plan(Operation("mousemove", dict(x=20, y=60)), mouse_up(1), up("Control_L")))
        result = await self.send(self.plan(Operation("mousemove", dict(x=0, y=0)), mouse_down(3),
                                      Operation("mousemove", dict(x=40, y=90)), mouse_up(3),
                                      Operation("scroll", dict(direction="left"))))
        self.assertEqual((result.total, result.confirmed, result.uncertain), (5, 5, 0))
        self.assertEqual(self.device.events, [
            ("down", "Control_L"), ("down", 1), ("move", -505, -180),
            ("move", -499, -160), ("move", -492, -140), ("up", 1),
            ("up", "Control_L"), ("move", -512, -200), ("down", 3),
            ("move", -499, -170), ("move", -485, -140), ("move", -472, -110),
            ("up", 3), ("scroll", "left")])
        self.assertFalse(self.ex.held)

    async def test_typing_delta_and_exact_once(self):
        self.make()
        delta = replace(command(""), phase="delta", stream="type", delay_ms=2,
                        text="甲😀", arguments_json=None)
        final = replace(command("type('甲😀乙')"), offset=2, text="乙", stream="type", delay_ms=2)
        actions = [a for f in (delta, delta, final, final)
                   for a in dispatch(self.desktop, f)]
        self.assertEqual(len(actions), 2)
        for action in actions:
            self.ex.submit(action)
        for label in dict.fromkeys(a.action_id for a in actions):
            result = await self.result()
            self.assertEqual((result.action_id, result.total, result.confirmed), (label, 1, 1))
        await self.ex.aclose()
        self.assertEqual([r async for r in self.results], [])
        self.assertEqual(self.device.events, [("text", c) for c in "甲😀乙"])

    async def test_latest_is_not_a_substitute_and_layout_changes(self):
        ex = self.make(frame_capacity=2)
        ex.bind(frame(11), SCREEN)
        await self.send(self.raw("click", {"x": 2, "y": 3}))
        for field in (dict(capture_id="fake"), dict(captured_ns=9), dict(height=23)):
            action = self.raw()
            await self.send(replace(action, basis=Basis("req", 0, replace(frame(10), **field))),
                            "not_sent")
        ex.bind(frame(12), SCREEN)
        await self.send(self.raw(), "not_sent")
        self.assertFalse(ex.bind(frame(10), SCREEN))
        ex.bind(frame(13), ((0, 0, 512, 768),))
        await self.send(self.raw(seq=12), "not_sent")
        await self.send(self.raw("mousemove", {"x": 2, "y": 3}, seq=13))
        self.assertEqual(self.device.events,
                         [("move", -510, -197), ("down", 1), ("up", 1), ("move", 2, 3)])

    async def test_negative_monitors_holes_and_exclusive_edges(self):
        ex = self.make()
        ex.bind(frame(11), ((-256, 0, 0, 384), (0, -384, 256, 0)))
        for x, y in ((0, 0), (256, 384), (512, 383), (1, 768), (-1, 1), (True, 500)):
            await self.send(self.raw("mousemove", dict(x=x, y=y), seq=11), "not_sent")
        for x, y in ((0, 384), (511, 383)):
            await self.send(self.raw("mousemove", dict(x=x, y=y), seq=11))
        self.assertEqual(self.device.events, [("move", -256, 0), ("move", 255, -1)])

    async def test_limits_and_atomic_invalid_tail(self):
        self.make()
        self.assertEqual(allowed_keys(InputOptions().platform), DESKTOP_KEYS)
        for name, args in (
            ("key", {"chords": [["F8"]]}), ("key", {"chords": [["F9"]]}),
            ("key", {"chords": [["F10"]]}), ("key", {"chords": [["Ctrl"]]}),
            ("key", {"chords": [["a", "A"]]}), ("key", {"chords": [["a"]] * 61}),
            ("keydown", {"chords": [["a", "b"]]}), ("key", {"chords": [["Alt_L", "F2"]]}),
            ("click", {"button": 2, "repeat": 41}), ("click", {"button": False}),
            ("type", {"text": "bad\0"}), ("type", {"text": "a", "delay_ms": 101}),
            ("type", {"text": "a", "allow_paste": True}), ("scroll", {"direction": "bad"}),
            ("mousemove", {"x": 0, "y": 768}), ("mouseup", {"button": 1}),
            ("keyup", {"chords": [["a"]]}), ("shell", {})):
            with self.subTest(name=name, args=args):
                steps = [{"name": "type", "arguments": {"text": "x"}},
                         {"name": name, "arguments": args}]
                await self.send(self.raw("sequence", {"steps": steps}), "not_sent")
        await self.send(replace(self.raw(), arguments_json='{"text":"a","text":"b"}'), "not_sent")
        self.assertFalse(self.device.events)

    async def test_negotiation_and_reserved_shortcuts(self):
        self.make(options=BASIC_INPUT)
        for steps in ((down("a"),), (down("Control_L"),), (mouse_down(1),), (down("a"), up("a"))):
            action = self.plan(*steps)
            await self.send(action, "not_sent")
            # Independent server/grant pairs must not reuse the restarted action counter.
            self.desktop = Desktop(SCOPE, options=EXTENDED)
            self.make(options=BASIC_INPUT)
        await self.send(self.plan(down("Control_L"), press("c"), up("Control_L")))
        self.make()
        await self.send(self.plan(down("Control_L"), down("Alt_L")))
        await self.send(self.raw("key", {"chords": [["t"]]}), "not_sent")
        self.assertEqual(self.ex.held, {"Control_L", "Alt_L"})
        await self.send(self.plan(up("Alt_L"), up("Control_L")))
        self.assertFalse(self.ex.held)

    async def test_stop_from_other_thread_during_typing_cancels_queue_and_releases(self):
        pressed = threading.Event()
        resume = threading.Event()

        class Slow(Device):
            def text(self, char):
                super().text(char)
                pressed.set()
                resume.wait(1)

        ex = self.make(Slow())
        ex.submit(self.plan(down("Control_L"), mouse_down(1), Operation("type", dict(text="秘密"))))
        self.assertTrue(await asyncio.to_thread(pressed.wait, 1))
        ex.submit(self.plan(Operation("click", dict(button=2))))
        await asyncio.to_thread(ex.stop, Control(SCOPE, 0, "manual", 20))
        resume.set()
        results = [await anext(self.results), await anext(self.results)]
        self.assertEqual({r.status for r in results}, {"partial", "cancelled"})
        partial, = [r for r in results if r.status == "partial"]
        self.assertEqual((partial.total, partial.confirmed, partial.uncertain), (3, 2, 1))
        self.assertNotIn("秘", partial.reason)
        self.assertEqual(self.device.events, [("down", "Control_L"), ("down", 1),
                                              ("text", "秘"), ("up", 1), ("up", "Control_L")])
        self.assertFalse(ex.held)

    async def test_stop_not_dependent_on_loop_while_tapping(self):
        down = threading.Event()
        up = threading.Event()

        class Signal(Device):
            def down(self, key):
                super().down(key)
                down.set()

            def up(self, key):
                super().up(key)
                up.set()

        ex = self.make(Signal(), options=replace(FULL, tap_ms=500), capacity=1)
        ex.submit(self.plan(press("a"), press("b")))
        self.assertTrue(down.wait(1))
        ex.submit(self.plan(press("c")))
        ex.stop(Control(SCOPE, 1, "pause"))
        self.assertTrue(up.wait(0.25))  # Deliberately block event loop while worker releases.
        await self.result("not_sent")
        await self.result("partial")
        self.assertEqual(self.device.events, [("down", "a"), ("up", "a")])

    async def test_manual_pause_generation_and_revoke(self):
        ex = self.make()
        ex.stop(Control(SCOPE, 0, "manual", 20))
        for generation, stamp in ((0, 19), (0, 20), (1, 21), (0, None)):
            ex.stop(Control(SCOPE, generation, "handoff", stamp))
        ex.bind(frame(22), SCREEN)
        await self.send(self.raw(seq=22), "not_sent")
        ex.stop(Control(SCOPE, 0, "handoff", 22))
        await self.send(self.raw(seq=22), "not_sent")
        ex.bind(frame(23), SCREEN)
        await self.send(self.raw(seq=23))
        ex.stop(Control(SCOPE, 1, "pause"))
        ex.stop(Control(SCOPE, 2, "cancel"))
        ex.stop(Control(SCOPE, 2, "resume"))
        await self.send(self.raw(seq=23, generation=2), "not_sent")
        ex.stop(Control(SCOPE, 3, "resume"))
        await self.send(self.raw(seq=23, generation=3), "not_sent")
        ex.bind(frame(24), SCREEN)
        await self.send(self.raw(seq=24), "not_sent")
        await self.send(self.raw(seq=24, generation=3))
        ex.stop(Control(SCOPE, 3, "revoke"))
        ex.stop(Control(SCOPE, 4, "resume"))
        ex.submit(self.raw(seq=24, generation=4))
        await ex.aclose()
        self.assertEqual(ex.generation, 3)
        self.assertEqual(self.device.events, [("text", "x")] * 2)

    async def test_cooperation_does_not_bypass_pause_and_disconnect(self):
        ex = self.make(manual_priority=False)
        ex.stop(Control(SCOPE, 0, "manual", 12))
        await self.send(self.plan(down("a"), mouse_down(3)))
        ex.stop(Control(SCOPE, 1, "pause"))
        await self.send(self.raw(generation=1), "not_sent")
        await ex.aclose()
        self.assertFalse(ex.held)
        self.assertEqual(self.device.events[-2:], [("up", 3), ("up", "a")])
        fresh = replace(SCOPE, epoch=2)
        new = self.make(grant=replace(GRANT, scope=fresh))
        old = self.raw()
        new.submit(old)
        await self.send(replace(old, basis=replace(old.basis, frame=frame(10, fresh))))
        self.assertEqual(self.device.events, [("text", "x")])

    async def test_no_authority_grant(self):
        for grant in (replace(GRANT, video=False), replace(GRANT, input=False)):
            self.make(grant=grant)
            await self.send(self.raw(), "not_sent")
            self.assertFalse(self.device.events)

    async def test_rejected_move_stops_entire_call_including_semicolon(self):
        class Refuse(Device):
            def move(self, x, y):
                raise Refused

        self.make(Refuse())
        result = await self.send(self.plan(Operation("mousemove", dict(x=2, y=3)),
                                      Operation("click", dict(button=1)),
                                      Operation("click", dict(button=1))), "failed")
        self.assertEqual(self.device.events, [])
        self.assertEqual((result.confirmed, result.uncertain, result.total), (0, 0, 3))

    async def test_refusal_before_cross_turn_release_clears_only_owned_holds(self):
        class RefuseA(Device):
            def down(self, key):
                if key == "a":
                    raise Refused
                super().down(key)

        self.make(RefuseA())
        await self.send(self.plan(down("Control_L"), mouse_down(1)))
        result = await self.send(self.plan(press("a"), up("Control_L"), mouse_up(1)), "failed")
        self.assertTrue(result.holds_cleared)
        self.assertFalse(self.ex.held or self.desktop.held)
        await self.send(self.plan(press("s")))
        self.assertEqual(self.device.events, [("down", "Control_L"), ("down", 1), ("up", 1),
                                              ("up", "Control_L"), ("down", "s"), ("up", "s")])

    async def test_clear_only_own_modifiers_and_tap_duration(self):
        self.make()
        start = perf_counter_ns()
        await self.send(self.plan(down("Shift_L"), Operation("type", dict(text="字", clearmodifiers=True)),
                                  up("Shift_L"), press("a")))
        self.assertGreaterEqual(perf_counter_ns() - start, 35000000)
        self.assertEqual(self.device.events, [("down", "Shift_L"), ("up", "Shift_L"),
                                              ("text", "字"), ("down", "Shift_L"),
                                              ("up", "Shift_L"), ("down", "a"), ("up", "a")])

    async def test_focus_switch_and_ambiguous_paste_never_replay(self):
        class Switching(Device):
            def text(self, char):
                super().text(char)
                self.focus += 1

        self.make(Switching())
        await self.send(self.raw("type", {"text": "甲乙"}), "partial")
        # A distinct action on the same observation is not an implicit continuation.
        await self.send(self.raw("type", {"text": "丙"}))
        self.assertEqual(self.device.events, [("text", "甲"), ("text", "丙")])

        class Ambiguous(Device):
            def paste(self, text, guard):
                guard()
                self.events.append(("paste", text))
                raise Uncertain("never report private text")

        self.make(Ambiguous(), options=replace(FULL, type_paste=True))
        act = self.raw("type", {"text": "甲" * 32, "allow_paste": True})
        result = await self.send(act, "unknown")
        self.assertEqual(result.uncertain, 1)
        self.assertNotIn("private", result.reason)
        self.ex.submit(act)
        self.assertEqual(await self.result("unknown"), result)
        await self.send(self.raw("type", {"text": "丙"}))
        self.assertEqual(self.device.events, [("paste", "甲" * 32), ("text", "丙")])

    async def test_absent_paste_status_is_not_permission_to_retry(self):
        class NoReceipt(Device):
            def paste(self, text, guard):
                guard()
                self.events.append(("paste", text))
                return None

        self.make(NoReceipt(), options=replace(FULL, type_paste=True, paste_threshold=1))
        await self.send(self.raw("type", {"text": "甲", "allow_paste": True}), "unknown")
        self.assertEqual(self.device.events, [("paste", "甲")])

    async def test_paste_requires_permission_and_safe_fallback(self):
        self.make(options=replace(FULL, type_paste=True, paste_threshold=2))
        await self.send(self.raw("type", {"text": "ab", "allow_paste": True}))
        self.device.accept_paste = True
        await self.send(self.raw("type", {"text": "cd"}))
        await self.send(self.raw("type", {"text": "ef", "allow_paste": True}))
        self.assertEqual(self.device.events, [("text", c) for c in "abcd"] + [("paste", "ef")])

    async def test_separate_actions_cannot_borrow_paste_threshold(self):
        started = threading.Event()
        resume = threading.Event()

        class Slow(Device):
            def text(self, char):
                super().text(char)
                if char == "a":
                    started.set()
                    resume.wait(1)

        ex = self.make(Slow(), options=replace(FULL, type_paste=True, paste_threshold=4))
        self.device.accept_paste = True
        actions = [self.raw("type", {"text": text, "allow_paste": True})
                   for text in ("a", "bc", "de")]
        ex.submit(actions[0])
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        ex.submit(actions[1])
        ex.submit(actions[2])
        resume.set()
        results = [await self.result() for _ in range(3)]
        self.assertEqual([r.action_id for r in results], [a.action_id for a in actions])
        self.assertEqual(self.device.events, [("text", c) for c in "abcde"])

    async def test_full_queue_does_not_poison_independent_action_on_same_frame(self):
        started = threading.Event()
        resume = threading.Event()

        class Slow(Device):
            def text(self, char):
                super().text(char)
                started.set()
                resume.wait(1)

        ex = self.make(Slow(), capacity=1)
        ex.submit(self.raw())
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        await self.send(self.raw(), "not_sent")
        resume.set()
        await self.result()
        await self.send(self.raw())
        ex.bind(frame(11), SCREEN)
        await self.send(self.raw(seq=11))
        self.assertEqual(self.device.events, [("text", "x")] * 3)

    async def test_real_batch_marker_repeat_and_delay(self):
        self.make()
        action = self.plan(Operation("click", dict(button=1, repeat=2, delay_ms=10)),
                           replace(press("a", repeat=2), batch_start=True))
        start = perf_counter_ns()
        result = await self.send(action)
        self.assertGreaterEqual(perf_counter_ns() - start, 80000000)
        self.assertEqual(result.total, 2)
        self.assertEqual(self.device.events, [("down", 1), ("up", 1)] * 2 +
                         [("down", "a"), ("up", "a")] * 2)

    async def test_failed_cleanup_is_visible_and_stops_further_authority(self):
        class Refuse(Device):
            def up(self, key):
                self.events.append(("refused", key))
                raise Refused

        ex = self.make(Refuse())
        await self.send(self.plan(down("a")))
        ex.stop(Control(SCOPE, 0, "manual", 15))
        await ex.aclose()
        self.assertTrue(ex.cleanup_failed)
        self.assertEqual(ex.held, {"a"})
        self.assertEqual(self.device.events, [("down", "a"), ("refused", "a")])

    async def test_unknown_release_terminates_and_never_resends(self):
        class Failed(Device):
            def up(self, key):
                super().up(key)
                raise Uncertain

        ex = self.make(Failed())
        await self.send(self.plan(press("a")), "unknown")
        await ex.aclose()
        self.assertTrue(ex.cleanup_failed)
        self.assertEqual(self.device.events, [("down", "a"), ("up", "a")])
