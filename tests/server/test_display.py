"""Frame-origin and pixel-centre checks without a real display or codec."""

import json
import unittest
from dataclasses import replace

from inference.api import RGB
from server.actions.desktop import Desktop
from server.observation import Region
from server.observation.display import Display
from server.observation.live import Latest, to_source, validate
from shared.events import Video
from tests.server.fakes import GRANT, SCOPE, frame
from tests.server.test_actions import TIMED_PROFILE, command, dispatch, payload
from tests.server.test_live import EXTENDED


def sample(display, seq=10):
    w, h = display.grid
    ref = replace(frame(seq), width=display.bounds[2], height=display.bounds[3])
    return display.bind(ref, RGB(seq, w, h, bytes(w * h * 3)))


class Geometry(unittest.TestCase):
    def test_all_custom_scales_and_rounding(self):
        for scale, content in (("1/1", (1921, 1081)), ("3/4", (1441, 811)),
                               ("2/3", (1281, 721)), ("1/2", (961, 541)),
                               ("1/3", (640, 360)), ("1/4", (480, 270))):
            with self.subTest(scale=scale):
                display = Display(((-1921, -1, 0, 1080),), scale)
                view = sample(display)
                self.assertEqual(view.content, Region(0, 0, *content))
                for width, grid in zip(content, display.grid):
                    self.assertTrue(0 <= grid - width < 32 and grid % 32 == 0)
                self.assertEqual(to_source(view, 10, 20),
                                 (int(10.5 * 1921 / content[0]), int(20.5 * 1081 / content[1])))
                for x, y in ((content[0], 0), (0, content[1]), (-1, 1), (True, 0)):
                    with self.assertRaises(ValueError):
                        to_source(view, x, y)

    def test_default_resizes_through_video_and_centered_letterbox(self):
        full = sample(Display(((0, 0, 1920, 1080),)))
        self.assertEqual(to_source(full, 1, 1), (2, 2))
        self.assertEqual(to_source(full, 1279, 735), (1919, 1079))
        square = sample(Display(((-500, 0, 500, 1000),)))
        self.assertEqual(square.content, Region(280, 0, 720, 736))
        self.assertEqual(to_source(square, 280, 0), (0, 0))
        self.assertEqual(to_source(square, 999, 735), (999, 999))
        for x in (279, 1000):
            with self.assertRaises(ValueError):
                to_source(square, x, 123)

    def test_monitor_holes_reject_whole_batch_and_ink(self):
        view = sample(Display(((-512, 0, 0, 512), (0, -256, 512, 256)), "1/2"))
        self.assertEqual(to_source(view, 10, 128), (21, 257))
        self.assertEqual(to_source(view, 256, 0), (513, 1))
        for x, y in ((10, 127), (300, 256)):
            with self.assertRaises(ValueError):
                to_source(view, x, y)
        desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        drag = command("down('a');drag(10,128,10,127)")
        self.assertFalse(dispatch(desk, drag, view))
        self.assertFalse(desk.held or desk.pending)
        ink = replace(drag, name="annotate", call_id="ink", arguments_json=json.dumps(
            {"shape": "line", "points": [[10, 128], [10, 127]]}))
        self.assertFalse(desk.plan(ink, view, GRANT, 0))

    def test_negotiated_binding_rejects_untrusted_geometry(self):
        for rects, scale in (((), "fixed"), (((0, 0, 1, 2),), "1/2"),
                             (((0, 0, 512, 512),), "2/4"), (((True, 0, 512, 512),), "legacy"),
                             (((0, 0, 8192, 8192),), "1/1")):
            with self.assertRaises(ValueError):
                Display(rects, scale)
        d = Display(((0, 0, 512, 512),), "1/2")
        view = sample(d)
        with self.assertRaises(ValueError):
            validate(replace(view, content=Region(0, 0, 240, 240)), SCOPE)
        with self.assertRaises(ValueError):
            d.bind(replace(view.source, width=511), view.image)
        with self.assertRaises(ValueError):
            d.bind(view.source, replace(view.image, seq=9))


class Capture(unittest.IsolatedAsyncioTestCase):
    async def test_source_is_original_capture_and_layout(self):
        display = Display(((0, 0, 512, 512),), "1/2")
        async def decode(video):
            return sample(display, video.frame.seq).image

        latest = Latest(SCOPE, decode, display=display)
        first, second = sample(display), sample(display, 11)
        await latest.ingest(Video(first.source, b"frame 10"))
        basis = latest.select(after_seq=None)
        await latest.ingest(Video(second.source, b"frame 11"))
        self.assertEqual(latest.select(after_seq=10).source, second.source)
        action, = dispatch(Desktop(SCOPE), command("move(10,20)"), basis)
        self.assertEqual(payload(action), {"x": 21, "y": 41})
        self.assertEqual(action.basis.frame, first.source)
        async def substituted(video):
            return replace(first, source=replace(first.source, capture_id="other"))
        with self.assertRaises(ValueError):
            await Latest(SCOPE, substituted, display=display).ingest(Video(first.source, b""))
        async def unbound(video):
            return replace(first, display=None)
        with self.assertRaises(ValueError):
            await Latest(SCOPE, unbound, display=display).ingest(Video(first.source, b""))
