"""Model-space shapes use the same bounds, permissions and wire as raw annotations."""
from dataclasses import replace
import json
import unittest

from client.input.contract import Binding, decode as decode_action
from client.input.timeline import expand
from inference.models import Model
from server.actions.desktop import Desktop
from server.harness.guidance import instruction_for
from shared.events import Overlay
from shared.wire import decode, encode
from tests.engine.public_fixtures import tokens
from tests.engine.test_output import batch
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_display import Display, sample
from tests.server.test_live import EXTENDED
from .test_js_stream import parser
from .test_timed_actions import PROFILE, SCREEN, TIMED, commands, fragment


def desktop(**options):
    return Desktop(SCOPE, options=replace(EXTENDED, **options), profile=PROFILE)


def draw(code, view, grant=GRANT):
    desk = desktop()
    overlay, = [decode(encode(cmd)) for route in desk.routes(fragment(code), view, grant)
                for cmd in desk.plan(route, view, grant, 0)]
    if not isinstance(overlay, Overlay) or overlay.kind != "ink":
        raise AssertionError(overlay)
    return json.loads(overlay.payload_json)


class ShapeCalls(unittest.TestCase):
    def test_bounds_before_source_scaling_and_offset(self):
        for w, h in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440)]:
            view = sample(Display(((-w, 0, 0, h),), "auto"))
            area = view.content
            for code, kind, bounds in [
                ("circle(695,355,48)", "circle", [[647, 307], [743, 403]]),
                ("ellipse(695,355,48,22)", "circle", [[647, 333], [743, 377]]),
                ("box(900,262,1005,335)", "box", [[900, 262], [1005, 335]]),
                ("annotate({shape:'circle',points:[[695,355],[48,22]]})",
                 "circle", [[695, 355], [48, 22]]),
            ]:
                with self.subTest(width=w, code=code):
                    actual = draw(code, view, replace(GRANT, input=False))
                    expected = [[int((x - area.x + .5) * w / area.width),
                                 int((y - area.y + .5) * h / area.height)] for x, y in bounds]
                    self.assertEqual((actual["shape"], actual["points"]), (kind, expected))

    def test_only_authorized_styles_and_nonempty_active_bounds(self):
        view = sample(Display(((0, 0, 1280, 720),), "auto"))
        style = "{color:'red',persistent:true,text:'A'}"
        mark = draw(f"ellipse(100,60,48,22,{style})", view)
        self.assertEqual((mark["color"], mark["duration_ms"], mark["text"]), ("red", 30000, "A"))
        for code in ("circle(1,1,0)", "circle(20,20,true)", "ellipse(20,20,10,-1)",
                     "box(10,10,10,20)", "box(20,20,40,20)", "circle(100,710,10)",
                     "box(0,0,1280,719)", "circle(10,10,2,{points:[]})",
                     "ellipse(10,10,2,3,{shape:'clear'})", "box(10,10,20,20,{color:'white'})",
                     "group(() => { click(10,10); circle(10,10,2); })"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                draw(code, view)
        with self.assertRaisesRegex(ValueError, "lane not authorized"):
            draw("circle(10,10,2)", view, replace(GRANT, overlay=False))
        with self.assertRaisesRegex(ValueError, "persistent marks unavailable"):
            list(commands(desktop(persistent_marks=False), fragment(f"circle(10,10,2,{style})")))

    def test_both_envelopes_stream_once_without_keyboard_or_pointer(self):
        calls = ["circle(50,50,15)", ";ellipse(100,60,48,22)", ";box(52,38,148,82)"]
        for model in Model:
            with self.subTest(model=model):
                desk = desktop()
                engine, tail = parser(model, "".join(calls))
                seen = set()
                for call in calls:
                    self.assertFalse(engine.feed(batch(tokens(call[:-1]))))
                    event, = engine.feed(batch(tokens(")")))
                    mark, = commands(desk, event)
                    self.assertIsInstance(mark, Overlay)
                    seen.add(mark.overlay_id)
                final, = engine.feed(batch(tokens(tail), finish="stop"))
                self.assertFalse(list(commands(desk, final)))
                engine.reconcile("req", [final])
                self.assertEqual(len(seen), 3)

    def test_motion_units_and_axes_match_device_timeline(self):
        code = ("drag(10,10,40,20,200,{path:[[20,30]]});"
                "moveBy(-4,2);scroll(80,50,1,-3);key('w',120)")
        action, = commands(desktop(), fragment(code))
        binding = Binding.make(view(10).source, SCREEN)
        program = decode_action(decode(encode(action)), binding, TIMED)
        drag, relative, scroll, key = program[0].motions
        # Scale positions and deltas, but apply the negative origin only to positions.
        x, y = SCREEN[0][:2]
        self.assertEqual(drag.points, ((x + 20, y + 30), (x + 40, y + 90), (x + 80, y + 60)))
        self.assertEqual(relative.delta, (-8, 6))
        self.assertEqual(scroll.points, ((x + 160, y + 150),))
        steps = expand(program, 1, 0, tap_ms=35)
        self.assertEqual([s.args[0] for s in steps if s.verb == "scroll"],
                         ["left", "down", "down", "down"])
        self.assertEqual([(s.verb, s.due) for s in steps if s.args == key.keys],
                         [("down", 200_000_000), ("up", 320_000_000)])

    def test_instructions_are_scoped_to_overlay_and_dialect(self):
        desk = desktop()
        for enabled in (True, False):
            grant = replace(GRANT, overlay=enabled)
            description = desk.declarations(grant)[0]["function"]["description"]
            for lang in ("en", "zh"):
                prompt = instruction_for(grant, desk, lang)
                for name in ("circle(cx,cy,r)", "ellipse(cx,cy,rx,ry)", "box(x1,y1,x2,y2)"):
                    self.assertEqual(name in description, enabled)
                    self.assertEqual(name in prompt, enabled)
                self.assertEqual("opposite corners" in prompt, enabled)
                self.assertIn("+right/+down", prompt)
                self.assertIn("+left/+up", prompt)
        desk = Desktop(SCOPE, options=EXTENDED)
        tools = {t["function"]["name"]: t["function"] for t in desk.declarations(GRANT)}
        self.assertIn("opposite corners", tools["js"]["description"])
        self.assertIn("ellipse(", str(tools))
