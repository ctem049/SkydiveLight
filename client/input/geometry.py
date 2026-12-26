"""Per-frame binding for backends with distinct capture pixels and input units."""
from dataclasses import dataclass
from fractions import Fraction
from math import floor

from .contract import Binding, Rect, Refusal, Refused, rect, _inside


@dataclass(frozen=True, slots=True)
class DisplayMap:
    source: Rect
    native: Rect

    def __post_init__(self):
        rect(self.source)
        rect(self.native)

    def project(self, point):
        if not _inside(self.source, point):
            raise ValueError("outside capture")
        return tuple(self.native[i] + (point[i] - self.source[i])
                     * (self.native[i+2] - self.native[i]) // (self.source[i+2] - self.source[i])
                     for i in (0, 1))

    def precise(self, point):
        return tuple(self.native[i] + (point[i] - self.source[i])
                     * Fraction(self.native[i+2] - self.native[i], self.source[i+2] - self.source[i])
                     for i in (0, 1))


@dataclass(frozen=True, slots=True)
class MappedBinding(Binding):
    """Authorize the source atlas separately from negative or scaled native origins."""
    source: Binding
    displays: tuple[DisplayMap, ...]

    @classmethod
    def from_displays(cls, frame, monitors, displays):
        source = Binding.make(frame, monitors)
        maps = tuple(sorted(displays, key=lambda d: d.source))
        if tuple(m.source for m in maps) != source.monitors:
            raise ValueError("layout changed")
        for i, display in enumerate(maps):
            for other in maps[:i]:
                for a, b in ((display.source, other.source), (display.native, other.native)):
                    if all(max(a[j], b[j]) < min(a[j+2], b[j+2]) for j in (0, 1)):
                        raise ValueError("ambiguous display")
        return cls(frame, tuple(m.native for m in maps), source.origin, source, maps)

    @property
    def layout(self):
        return self.displays

    def point(self, x, y):
        pixel = self.source.point(x, y)
        return next(d.project(pixel) for d in self.displays if _inside(d.source, pixel))

    def relative(self, cursor, delta):
        return self.translate(cursor, delta)[0]

    def translate(self, cursor, delta, previous=None):
        """Keep exact atlas coordinates between steps. Only native output is quantized."""
        for d in self.displays:
            if _inside(d.native, cursor):
                source = (previous if previous is not None else
                          DisplayMap(d.native, d.source).precise(cursor))
                target = tuple(a + b for a, b in zip(source, delta))
                for screen in self.displays:
                    if _inside(screen.source, target):
                        return tuple(map(floor, screen.precise(target))), target
        raise Refused(Refusal.POINT_SCOPE)


def relative_target(binding, origin, delta):
    """Stop at the first uncovered pixel, including a hole between displays."""
    start = tuple(map(floor, origin))
    if not binding.contains(start):
        raise Refused(Refusal.POINT_SCOPE)
    end = tuple(a + b for a, b in zip(origin, delta))
    fraction = binding.covered_fraction(start, tuple(map(floor, end)))
    if fraction >= 1 and binding.contains(end):
        return end, False
    # Sample just inside the authorized side of the last pixel boundary.
    target = tuple(floor(p + .5 + d * fraction - (1e-7 if d > 0 else -1e-7))
                   for p, d in zip(start, delta))
    if not binding.contains(target):
        raise Refused(Refusal.POINT_SCOPE)
    return target, True


class RelativeMotion:
    """Device-worker state, never shared between sessions or stored on a frame."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._expected = self._source = None

    def move(self, binding, cursor, delta, submit):
        previous = self._source if self._expected == (binding.layout, cursor) else None
        self.reset()
        if isinstance(binding, MappedBinding):
            if previous is None:
                _, previous = binding.translate(cursor, (0, 0))
            source, clipped = relative_target(binding.source, previous, delta)
            native, source = binding.translate(cursor, (0, 0), source)
        else:
            native, clipped = relative_target(binding, cursor, delta)
        if not clipped or native != cursor:
            submit(native)
        if isinstance(binding, MappedBinding):
            self._expected, self._source = (binding.layout, native), source
        if clipped:
            dx, dy = (n - c for n, c in zip(native, cursor))
            return f"moveBy limited at display edge (device delta {dx}, {dy})"
        return ""
