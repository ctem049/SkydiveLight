"""Shared target geometry, independent of capture and inference libraries."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

from .preferences import SCALES


VIDEO = (1920, 1080)
MODEL = (1280, 736)


def _aligned(n):
    return (n + 31) // 32 * 32


@lru_cache(maxsize=128)
def auto_size(width, height):
    """Fit native aspect to the reference patch count, without enlarging the source."""
    long, short = max(width, height), min(width, height)
    lengths = range(1, min(long, 8192) + 1)

    def other(n):
        return max(1, (n * short + long // 2) // long)

    def area(n):
        return max(128, _aligned(n)) * max(128, _aligned(other(n)))

    # Aligned area is a staircase. Compare the two steps around the budget
    # and use the largest content rectangle that fits the winning step.
    target = MODEL[0] * MODEL[1]
    below = bisect_right(lengths, target, key=area)
    if below < len(lengths) and area(below + 1) - target < target - area(below):
        below = bisect_right(lengths, area(below + 1), key=area)
    pair = below, other(below)
    return pair if width >= height else pair[::-1]


@dataclass(frozen=True, slots=True)
class Geometry:
    """Absolute, half-open (left, top, right, bottom) rectangles for one grant."""

    monitors: tuple[tuple[int, int, int, int], ...]
    scale: str = "fixed"

    def __post_init__(self):
        if not isinstance(self.scale, str) or self.scale not in SCALES:
            raise ValueError("unsupported display scale")
        if type(self.monitors) is not tuple or not self.monitors:
            raise ValueError("missing monitor layout")
        for rect in self.monitors:
            if (type(rect) is not tuple or len(rect) != 4 or any(type(v) is not int for v in rect)
                    or rect[2] <= rect[0] or rect[3] <= rect[1]):
                raise ValueError("invalid monitor")
        _, _, w, h = self.bounds
        if max(w, h) > 65536 or min(self.viewport[2:]) == 0:
            raise ValueError("unsupported desktop size")
        x, y = self.grid
        if min(x, y) < 128 or max(x, y) > 8192 or not 65536 <= x * y <= 8388608:
            raise ValueError("unsupported display grid")

    @property
    def bounds(self):
        left, top, right, bottom = zip(*self.monitors)
        x, y = min(left), min(top)
        return x, y, max(right) - x, max(bottom) - y

    @property
    def viewport(self):
        _, _, w, h = self.bounds
        if self.scale == "auto":
            return 0, 0, *auto_size(w, h)
        if self.scale == "fixed":
            ratio = min(VIDEO[0] / w, VIDEO[1] / h)
            x, y = round(w * ratio), round(h * ratio)
            return (VIDEO[0] - x) // 2, (VIDEO[1] - y) // 2, x, y
        n, d = map(int, self.scale.split("/"))
        return 0, 0, (w * n + d // 2) // d, (h * n + d // 2) // d

    @property
    def transport_size(self):
        """Intermediate canvas before the model resize in the original scale mode."""
        return VIDEO if self.scale == "fixed" else self.grid

    @property
    def grid(self):
        if self.scale == "fixed":
            return MODEL
        w, h = self.viewport[2:]
        if self.scale == "auto":
            return max(128, _aligned(w)), max(128, _aligned(h))
        return _aligned(w), _aligned(h)


def valid_scales(monitors):
    """Validate every profile against the same grid limits before authorization."""
    for scale in SCALES:
        try:
            Geometry(monitors, scale)
        except ValueError:
            continue
        yield scale
