"""Desktop tools through the public request and dispatcher."""

from dataclasses import replace
import json
import unittest

from inference.api import ToolFragment
from server.actions.desktop import Desktop
from server.actions.grammar import Limits
from tests.standalone_tools import Structured
from server.actions.short_js import ShortJS
from shared.events import Action, Control, Overlay, Receipt
from shared.protocol.desktop import DesktopProfile
from tests.server.fakes import GRANT, SCOPE, observe, view
from tests.server.test_live import EXTENDED, Run, until


TIMED_PROFILE = DesktopProfile("windows", "desktop", "short_js", True)


def command(code, **kwargs):
    return ToolFragment("req", 0, 10, "c", "js", "commit", 0,
                        arguments_json=json.dumps({"code": code}), **kwargs)


def dispatch(desk, event, frame=None, grant=GRANT):
    frame = frame or view(10)
    try:
        routes = desk.routes(event, frame, grant)
    except ValueError:
        return ()
    return tuple(action for route in routes for action in desk.plan(route, frame, grant, desk.generation))


def payload(action):
    return json.loads(action.arguments_json if isinstance(action, Action) else action.payload_json)


class ActionTests(unittest.TestCase):
    def dispatch(self, code, *, grant=GRANT, desk=None):
        return dispatch(desk or Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE),
                        command(code), grant=grant)

    def test_quoted_currency_and_code_are_text_only(self):
        literal = "$12 " + chr(96) + "echo $HOME" + chr(96) + " && exit"
        for quote in ("'", '"'):
            action, = self.dispatch(f"type({quote}{literal}{quote})")
            self.assertEqual(payload(action)["text"], literal)
        self.assertFalse(self.dispatch("type($HOME)"))

    def test_sequence_mapping_double_click_drag_and_scroll(self):
        action, = self.dispatch("move(20,30);doubleClick(20,30);drag(2,3,4,5);rightClick(8,9)")
        self.assertEqual(action.name, "timeline")
        motions = payload(action)["motions"]
        self.assertEqual(len(motions), 4)
        self.assertEqual(motions[0]["points"], [[40, 90]])
        self.assertEqual(motions[2]["points"], [[4, 9], [8, 15]])
        for dx, dy in ((0, -3), (0, 3), (-3, 0), (3, 0)):
            wheel, = self.dispatch(f"scroll(10,20,{dx},{dy})")
            self.assertEqual(payload(wheel)["motions"][0]["delta"], [dx, dy])

    def test_drag_button_and_chords(self):
        for button in ("left", "middle", "right"):
            self.assertTrue(self.dispatch(f"drag(1,2,3,4,{{button:'{button}'}})"))
        self.assertFalse(self.dispatch("drag(1,2,3,4,{button:'bad'})"))
        key, = self.dispatch("key('ctrl+shift+z');key('Enter')")
        self.assertEqual([v["keys"] for v in payload(key)["motions"]],
                         [["Control_L", "Shift_L", "z"], ["Return"]])

    def test_line_length_and_required_shape_points(self):
        for count in (1, 2, 3, 64, 65):
            args = {"shape": "line", "points": [[i, 1] for i in range(count)]}
            self.assertEqual(bool(self.dispatch(f"annotate({json.dumps(args)})")), 2 <= count <= 64)
        for args in ({"kind": "clear", "points": []}, {"shape": "clear"}, {"points": []}):
            self.assertFalse(self.dispatch(f"annotate({json.dumps(args)})"))

    def test_literal_text(self):
        typed, = self.dispatch("type('你好; && text')")
        self.assertEqual(payload(typed)["text"], "你好; && text")

    def test_invalid_tail_rejects_whole_call_without_held_state(self):
        for suffix in ("move(256,0)", "move(-1,1)", "click(8)", "click(1,2) junk", "mouseUp('bad')",
                       "drag(1,1,2,256)", "click(1,2,{count:0})", "key('ctrl+bogus')", "key('ctrl++c')",
                       "key('a',{hold:1,hold:2})", "type(unquoted words)", "key('a') | cat",
                       "type($(echo))", "type('unfinished", "view_image()"):
            with self.subTest(suffix=suffix):
                desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
                self.assertFalse(self.dispatch("down('ctrl');" + suffix, desk=desk))
                self.assertFalse(desk.held or desk.pending)
        self.assertFalse(self.dispatch("click(1,2)", grant=replace(GRANT, input=False)))

    def test_limits_and_overlay_contract(self):
        with self.assertRaises(ValueError):
            Limits(max_type_delay_ms=True)
        desk = Desktop(SCOPE, protocol=ShortJS(Limits(max_text_bytes=4)))
        self.assertFalse(self.dispatch("type('你好')", desk=desk))
        for kind in ("box", "arrow", "circle", "line", "label", "clear"):
            args = {"shape": kind, "points": []}
            if kind != "clear":
                args.update(points=[[1, 2]] if kind == "label" else [[1, 2], [3, 4]],
                            text="说明", color="mint", persistent=True)
            f = command(f"annotate({json.dumps(args)})")
            result, = dispatch(Desktop(SCOPE, options=EXTENDED), f, grant=replace(GRANT, input=False))
            self.assertIsInstance(result, Overlay)
            self.assertEqual(result.kind, "clear" if kind == "clear" else "ink")
            if kind != "clear":
                self.assertEqual(payload(result)["points"][0], [2, 6])
            self.assertFalse(dispatch(Desktop(SCOPE, options=EXTENDED), f, grant=replace(GRANT, overlay=False)))
        for bad in ({"shape": "arrow", "points": [[0, 0], [256, 1]]}, {"shape": "circle"},
                    {"shape": "clear", "text": "x"}, {"shape": "label", "points": [[1, 1]]},
                    {"shape": "line", "points": [[0, 0], [1, 1]], "color": "purple"}):
            f = command(f"annotate({json.dumps(bad)})")
            self.assertFalse(dispatch(Desktop(SCOPE, options=EXTENDED), f, grant=GRANT))

    def test_prefix_only_certified_literal_and_no_ambiguous_commit(self):
        for code in ("type('other')", "key('Enter')"):
            desk = Desktop(SCOPE, options=EXTENDED)
            delta = replace(command(""), phase="delta", arguments_json=None, text="甲😀", stream="type")
            first, = dispatch(desk, delta)
            self.assertEqual(payload(first)["text"], "甲😀")
            with self.assertRaises(ValueError):
                desk.routes(replace(command(code), stream="type", offset=2), view(10), GRANT)

    def test_partial_hold_is_not_confirmed_and_revoke_clears(self):
        desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        action, = self.dispatch("mouseDown('middle')", desk=desk)
        desk.record(Receipt(SCOPE, action.action_id, 0, "partial", 11))
        self.assertIn("button 2 state unknown", desk.feedback(view(11)))
        desk.invalidate(Control(SCOPE, 1, "revoke"))
        self.assertFalse(desk.held)


class ProtocolHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_models_same_harness_hold_move_release_and_pause(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=TIMED_PROFILE)
            first = await run.start()
            self.assertEqual([t["function"]["name"] for t in first.tools],
                             ["js", "update_plan"])
            self.assertIn("wait()", first.messages[0]["content"])
            first.emit(0, "hold", "js", args=command(
                "down('ctrl');mouseDown('left')").arguments_json)
            action = await run.command()
            self.assertEqual(action.name, "timeline")
            first.end()
            await until(lambda: bool(run.h.results))
            second = await run.start(11)
            self.assertIn("key Control_L dispatched down", second.messages[0])
            self.assertIn("button 1 dispatched down", second.messages[0])
            second.emit(0, "move", "js", args=command("move(2,3)").arguments_json)
            self.assertEqual(payload(await run.command())["motions"][0]["points"], [[4, 9]])
            second.emit(0, "release", "js",
                        args=command("mouseUp('left');up('ctrl')").arguments_json)
            await run.command()
            run.source.send(observe(12))
            text, _, _ = await second.added.get()
            self.assertNotIn("dispatched down", text)
            second.settle()
            second.emit(1, "again", "js", args=command("down('Alt')").arguments_json)
            await run.command()
            await run.h.control(Control(SCOPE, 1, "pause"))
            self.assertFalse(run.actions.held)
            await run.close()

    async def test_exec_stream_and_wait_without_replaying_interrupted_text(self):
        run = Run(self, protocol=None)
        first = await run.start()
        fragment = replace(command(""), request_id=first.id, phase="delta", stream="type",
                           text="甲😀", arguments_json=None)
        commit = replace(fragment, phase="commit", offset=2, text="乙",
                         arguments_json=command("type('甲😀乙')").arguments_json)
        first.public.send(fragment, fragment, commit, commit)
        self.assertEqual([payload(await run.command()) for _ in range(2)],
                         [{"text": "甲😀", "delay_ms": 2}, {"text": "乙", "delay_ms": 2}])
        first.public.send(replace(fragment, call_id="b"),
                          replace(fragment, call_id="b", phase="interrupted", offset=2, text=""),
                          replace(commit, call_id="b"))
        prefix, stop = await run.command(), await run.command()
        self.assertEqual(payload(prefix)["text"], "甲😀")
        self.assertEqual((stop.action_id, stop.phase, stop.offset, stop.arguments_json),
                         (prefix.action_id, "cut", 2, "{}"))
        first.emit(0, "w", "js", args=command("wait()").arguments_json)
        first.end()
        await until(lambda: bool(run.h.results))
        self.assertTrue(run.h.commands.empty())
        second = await run.start(11)
        self.assertIn("type interrupted", str(second.messages[-1]))

    async def test_replacement_keeps_dispatch_and_feedback(self):
        for protocol, name, args in ((Structured(), "click", '{"x":1,"y":2}'),
                                     (ShortJS(), "js", command("click(1,2)").arguments_json)):
            run = Run(self, protocol=protocol)
            first = await run.start()
            first.emit(0, "a", name, args=args)
            click = await run.command()
            self.assertIsInstance(click, Action)
            self.assertEqual(click.basis.frame.seq, 10)
            run.source.send(observe(11))
            self.assertIn("pending", (await first.added.get())[0])
            await run.close()
