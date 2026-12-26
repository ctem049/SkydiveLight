"""Negotiated full desktop. The virtual origin is used only to check monitor gaps."""

from bisect import bisect_left
from dataclasses import dataclass

from inference.api import RGB
from shared.events import FrameRef
from shared.protocol.geometry import Geometry, VIDEO, MODEL

from . import Region, View


def _video_pixel(i, axis):
    return round((i + .5) * VIDEO[axis] / MODEL[axis] - .5)


def _active_edge(v, axis):
    return bisect_left(range(MODEL[axis]), v, key=lambda i: _video_pixel(i, axis))


@dataclass(frozen=True, slots=True)
class Display(Geometry):
    @property
    def content(self):
        x, y, w, h = self.viewport
        if self.scale != "fixed":
            return Region(x, y, w, h)
        a, b = _active_edge(x, 0), _active_edge(y, 1)
        return Region(a, b, _active_edge(x + w, 0) - a, _active_edge(y + h, 1) - b)

    def bind(self, frame: FrameRef, image: RGB) -> View:
        region = Region(0, 0, *self.bounds[2:])
        if (frame.seq != image.seq or not frame.capture_id
                or (frame.width, frame.height) != self.bounds[2:]
                or (image.width, image.height) != self.grid):
            raise ValueError("capture differs from negotiated display")
        return View(frame, image, region, self.content, self)

    def point(self, x, y):
        if type(x) is not int or type(y) is not int:
            raise ValueError("expected integer pixel")
        if self.scale == "fixed":
            x, y = _video_pixel(x, 0), _video_pixel(y, 1)
        left, top, w, h = self.viewport
        if not left <= x < left + w or not top <= y < top + h:
            raise ValueError("outside desktop")
        ox, oy, width, height = self.bounds
        px = (2 * (x - left) + 1) * width // (2 * w)
        py = (2 * (y - top) + 1) * height // (2 * h)
        if not any(l <= ox + px < r and t <= oy + py < b for l, t, r, b in self.monitors):
            raise ValueError("monitor gap")
        return px, py
