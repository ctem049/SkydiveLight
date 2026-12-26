"""Client-side validation of the closed wire language, without a server dependency."""

import json
from collections import deque
from collections.abc import Callable
from math import ceil, hypot
from dataclasses import dataclass, fields
from enum import StrEnum, auto
from types import MappingProxyType
from typing import Protocol, cast

from shared.actions import ActionPlan
from shared.actions.capabilities import InputCapabilities
from shared.actions.commands import Command, Point, Timeline, bind
from shared.actions.keys import check_extra_keys, check_holds
from shared.events import Action, FrameRef
from shared.protocol.desktop import PLATFORMS, WINDOWS

from .. import Rect

Key = str | int  # Canonical physical key, or a mouse button (1/2/3).


class Interrupted(Exception):
    """Local authority changed before the current primitive could be submitted."""


class FrameExpired(Interrupted):
    """Only work based on frames through this sequence has lost authority."""

    def __init__(self, through):
        self.through = through
        super().__init__("video gap")


class TargetChanged(Interrupted):
    """The observed foreground or focus no longer matches the intended recipient."""


class Refusal(StrEnum):
    """Local diagnostics only. Never include target names, coordinates or key values."""
    DPI_SETUP = auto()
    SCREEN_QUERY = auto()
    LAYOUT_CHANGED = auto()
    NO_FOREGROUND = auto()
    OWNER_QUERY = auto()
    FOCUS_QUERY = auto()
    FOCUS_SCOPE = auto()
    WINDOW_SCOPE = auto()
    WINDOW_BOUNDS = auto()
    CAPTURE_SCOPE = auto()
    CURSOR_QUERY = auto()
    POINT_SCOPE = auto()
    HIT_SCOPE = auto()
    MODIFIER_BUSY = auto()
    SYSTEM_BUSY = auto()
    BUTTON_BUSY = auto()
    KEY_BUSY = auto()
    ALREADY_OWNED = auto()
    NOT_OWNED = auto()
    SHORTCUT_CONFLICT = auto()
    NO_AUTHORITY = auto()
    OS_REJECTED = auto()
    UNMAPPED_KEY = auto()
    CLIPBOARD_CHANGED = auto()


class Refused(Exception):
    """The current primitive definitely did not reach the device."""

    @property
    def code(self) -> str:
        if len(self.args) == 1 and type(self.args[0]) is Refusal:
            return self.args[0].value
        return "device_refused"


class Uncertain(Exception):
    """Delivery may have occurred. Do not replay."""


class Device(Protocol):
    """Called by one worker. check validates physical geometry and returns focus identity."""

    def check(self, monitors: tuple[Rect, ...], kind: str, point: Point | None) -> object: ...
    def cursor(self) -> Point: ...
    def down(self, key: Key) -> None: ...
    def up(self, key: Key) -> None: ...
    def move(self, x: int, y: int) -> None: ...
    def scroll(self, direction: str) -> None: ...
    def text(self, char: str) -> None: ...


class AuthorizedDevice(Device, Protocol):
    """Call permit immediately before each normal OS submit."""
    cleanup_failed: bool
    def bind_submit(self, permit: Callable[[], None]) -> None: ...
    def cleanup_up(self, key: Key) -> None:
        """Only release edges this device actually submitted, even on revoke."""
        ...


class BatchDevice(Protocol):
    """Optional optimizations. A partial submission must never be replayed."""
    def press_chord(self, keys: tuple[str, ...]) -> None: ...
    def click(self, button: int) -> None: ...


# Only these options are top-level negotiated flags. Local tunables stay off the wire.
OFFER_FLAGS = ("timed_keys", "input_ownership", "key_holds", "mouse_holds", "type_paste")

# Built-in adapters share the timed input API. Explicit choices, including
# extensions provided by custom backends, are checked against the actual device.
_COMMON_INPUT = frozenset((*OFFER_FLAGS, "timeline", "clear_queue"))
BUILTIN_INPUT = MappingProxyType({
    "windows": _COMMON_INPUT | {"game_mode"},
    "macos": _COMMON_INPUT,
    "linux": (_COMMON_INPUT - {"type_paste"}) | {"game_mode"},
})
_DEVICE_DEFAULT = cast(bool, object())


@dataclass(frozen=True, slots=True)
class InputOptions:
    timed_keys: bool = True
    input_ownership: bool = True
    key_holds: bool = True
    mouse_holds: bool = True
    type_paste: bool = _DEVICE_DEFAULT
    tap_ms: int = 35
    paste_threshold: int = 32
    game_mode: bool = _DEVICE_DEFAULT
    platform: str = WINDOWS.platform
    timeline: bool = True
    extra_keys: tuple[str, ...] = ()

    def __post_init__(self):
        if self.platform not in PLATFORMS:
            raise ValueError("unsupported device")
        for name in ("type_paste", "game_mode"):
            if getattr(self, name) is _DEVICE_DEFAULT:
                object.__setattr__(self, name, name in BUILTIN_INPUT[self.platform])
        for f in fields(self):
            if f.name not in ("tap_ms", "paste_threshold", "platform", "extra_keys") and type(getattr(self, f.name)) is not bool:
                raise ValueError("boolean capability required")
        check_holds(self.timed_keys, self.input_ownership, self.key_holds, self.mouse_holds)
        check_extra_keys(self.extra_keys)
        if self.timeline and not (self.timed_keys and self.input_ownership):
            raise ValueError("timeline requires timed keys and input ownership")
        integer(self.tap_ms, 1, 500)
        integer(self.paste_threshold, 1, 65536)

    def matches_profile(self, profile):
        return (self.platform == profile.platform and self.timeline == profile.timeline
                and self.extra_keys == profile.extra_keys)


def integer(n, low, high):
    if type(n) is not int or not low <= n <= high:
        raise ValueError("integer outside allowed range")
    return n


@dataclass(frozen=True, slots=True, kw_only=True)
class InputLimits:
    """Queue and lifetime bounds, independent of negotiated input capabilities."""
    capacity: int = 8
    frame_capacity: int = 8192
    recent_capacity: int = 128
    max_pending_bytes: int = 800000
    frame_age_s: int | None = 60
    action_lifetime_s: int = 120
    receipt_backlog: int = 1024
    timeout_capacity: int = 4096
    shutdown_ms: int = 3000
    same_key_wait_ms: int | None = 500

    def __post_init__(self):
        integer(self.capacity, 1, 65536)
        integer(self.frame_capacity, 1, 1048576)
        integer(self.recent_capacity, 1, 65536)
        integer(self.max_pending_bytes, 1, 2**31 - 1)
        if self.frame_age_s is not None:
            integer(self.frame_age_s, 1, 3600)
        integer(self.action_lifetime_s, 1, 3600)
        integer(self.receipt_backlog, 1, 1048576)
        integer(self.timeout_capacity, 1, 1048576)
        integer(self.shutdown_ms, 1, 60000)
        if self.same_key_wait_ms is not None:
            integer(self.same_key_wait_ms, 0, 120000)


DEFAULT_INPUT = InputOptions()


def rect(value) -> Rect:
    x, y, right, bottom = value
    for n in (x, y, right, bottom):
        integer(n, -(2**31), 2**31 - 1)
    if right <= x or bottom <= y:
        raise ValueError("empty screen")
    return x, y, right, bottom


def _inside(screen: Rect, point: Point):
    return screen[0] <= point[0] < screen[2] and screen[1] <= point[1] < screen[3]


def points_allowed(regions, points, *, cross_screen=False):
    """Shared policy for source or native coordinates. Clip drawing to real displays."""
    if cross_screen:
        return all(any(_inside(screen, point) for screen in regions) for point in points)
    return any(all(_inside(screen, point) for point in points) for screen in regions)


@dataclass(frozen=True, slots=True)
class Binding:
    frame: FrameRef
    monitors: tuple[Rect, ...]
    origin: Point

    @classmethod
    def make(cls, frame, monitors):
        for n in (frame.seq, frame.captured_ns):
            integer(n, 0, 2**63 - 1)
        for n in (frame.width, frame.height):
            integer(n, 1, 2**31 - 1)
        if not isinstance(frame.capture_id, str) or not frame.capture_id:
            raise ValueError("capture id required")
        screens = tuple(sorted(rect(value) for value in monitors))
        x = min(r[0] for r in screens)
        y = min(r[1] for r in screens)
        if (max(r[2] for r in screens) - x != frame.width or
                max(r[3] for r in screens) - y != frame.height):
            raise ValueError("source dimensions do not match monitor bounds")
        return cls(frame, screens, (x, y))

    @property
    def layout(self):
        return self.monitors

    def contains(self, point: Point):
        return any(_inside(screen, point) for screen in self.monitors)

    def point(self, x, y) -> Point:
        px = self.origin[0] + integer(x, 0, self.frame.width - 1)
        py = self.origin[1] + integer(y, 0, self.frame.height - 1)
        if not self.contains((px, py)):
            raise ValueError("monitor gap")
        return px, py

    def project_points(self, frame, points, *, cross_screen=False):
        """Project overlay anchors with the very same point() used for clicks."""
        if frame != self.frame:
            raise ValueError("overlay basis changed")
        projected = tuple(self.point(*p) for p in points)
        if not points_allowed(self.monitors, projected, cross_screen=cross_screen):
            raise ValueError("annotation outside authorized screen")
        return projected

    def relative(self, cursor, delta):
        if not self.contains(cursor):
            raise Refused(Refusal.POINT_SCOPE)
        return tuple(a + b for a, b in zip(cursor, delta))

    @staticmethod
    def _segment(start: Point, end: Point):
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        distance = hypot(dx, dy)
        count = 1 if distance < 8 else min(10, max(3, ceil(distance / 48)))
        return tuple((x + round(dx*i/count), y + round(dy*i/count))
                     for i in range(1, count + 1))

    @staticmethod
    def _crossing(a, b, target):
        # A pixel pair straddling a common edge, or one point in the overlap.
        crossing = []
        for i in (0, 1):
            lo, hi = max(a[i], b[i]), min(a[i+2], b[i+2])
            if hi < lo:
                return None
            if hi == lo:
                crossing.append((hi-1, hi) if a[i] < b[i] else (hi, hi-1))
            else:
                crossing.append((min(max(target[i], lo), hi-1),) * 2)
        if all(x != y for x, y in crossing):  # A corner alone is not a shared edge.
            return None
        return tuple(zip(*crossing))

    def _route(self, start, end):
        # Do not cross a virtual-desktop hole. Route only via connected authorized screens.
        queue = deque((r, ()) for r in self.monitors if _inside(r, start))
        visited = {r for r, _ in queue}
        while queue:
            screen, path = queue.popleft()
            if _inside(screen, end):
                return (*path, end)
            for other in self.monitors:
                if other not in visited and (pair := self._crossing(screen, other, end)):
                    visited.add(other)
                    queue.append((other, path + pair))
        raise Refused(Refusal.POINT_SCOPE)

    def drag(self, start: Point, end: Point) -> tuple[Point, ...]:
        """Plan the entire route before submitting its first move."""
        if not self.contains(start) or not self.contains(end):
            raise Refused(Refusal.POINT_SCOPE)
        direct = self._segment(start, end)
        if all(self.contains(p) and self._covered(q, p) for q, p in zip((start, *direct), direct)):
            return direct
        path = [start]
        for waypoint in self._route(start, end):
            if path[-1] == waypoint:
                continue
            for point in self._segment(path[-1], waypoint):
                if not self.contains(point) or not self._covered(path[-1], point):
                    raise Refused(Refusal.POINT_SCOPE)
                path.append(point)
        return tuple(path[1:])

    def _covered(self, start, end):
        return self.covered_fraction(start, end) >= 1

    def covered_fraction(self, start, end):
        # Intersect the line through pixel centers with each physical monitor.
        # Their intervals must cover the whole segment, not just the endpoints.
        spans = []
        for rect in self.monitors:
            lo, hi = 0.0, 1.0
            for axis in (0, 1):
                origin = start[axis] + 0.5
                delta = end[axis] - start[axis]
                left, right = rect[axis], rect[axis + 2]
                if delta:
                    a, b = (left-origin)/delta, (right-origin)/delta
                    lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
                elif not left <= origin < right:
                    break
            else:
                if lo <= hi:
                    spans.append((lo, hi))
        covered = 0.0
        for lo, hi in sorted(spans):
            if lo > covered:
                break
            covered = max(hi, covered)
        return covered


def _object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate field")
    return obj


def decode(action: Action, binding: Binding, options: InputOptions) -> tuple[Command, ...]:
    if type(action.arguments_json) is not str or len(action.arguments_json) > 1048576:
        raise ValueError("invalid payload")
    args = json.loads(action.arguments_json, object_pairs_hook=_object)
    plan = ActionPlan.read(action.name, args)
    caps = InputCapabilities.resolve(options, timeline=options.timeline)
    steps = bind(plan, caps, options.platform, binding.point,
                 phase=action.phase, compound=action.name == "sequence")
    for step in steps:
        if isinstance(step, Timeline):
            for motion in step.motions:
                for a, b in zip(motion.points, motion.points[1:]):
                    if not binding._covered(a, b):
                        raise ValueError("drag leaves active display")
    return steps
