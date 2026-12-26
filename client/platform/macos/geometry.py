"""A grant fixes window ownership and the source-to-Quartz transform."""
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from client.input.geometry import DisplayMap, MappedBinding
from client.input.contract import TargetChanged, rect


@dataclass(frozen=True)
class Surface:
    identifier: int
    pid: int
    bounds: tuple[int, int, int, int]
    scale: float
    name: str = field(compare=False, default="")
    display_id: str | None = None
    main: bool = field(compare=False, default=False)


def bounds(r):
    x, y = round(r.origin.x), round(r.origin.y)
    return x, y, x + round(r.size.width), y + round(r.size.height)


def displays():
    import Quartz as q
    from .bridge import display_uuid
    error, ids, count = q.CGGetActiveDisplayList(64, None, None)
    if error or not count:
        raise OSError("cannot read display layout")
    rows = []
    for ident in ids[:count]:
        mode = q.CGDisplayCopyDisplayMode(ident)
        scale = q.CGDisplayModeGetPixelWidth(mode) / q.CGDisplayModeGetWidth(mode)
        rows.append(Surface(int(ident), 0, bounds(q.CGDisplayBounds(ident)), scale,
                            display_id=display_uuid(ident), main=bool(q.CGDisplayIsMain(ident))))
    return tuple(sorted(rows, key=lambda r: (not r.main, r.identifier)))


def windows():
    import Quartz as q
    screens = displays()
    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly |
                                         q.kCGWindowListExcludeDesktopElements, 0) or ()
    for row in rows:
        if row.get(q.kCGWindowLayer) != 0 or not row.get(q.kCGWindowAlpha, 0):
            continue
        ok, box = q.CGRectMakeWithDictionaryRepresentation(row[q.kCGWindowBounds], None)
        if not ok:
            continue
        x, y, r, b = bounds(box)
        if x >= r or y >= b:
            continue
        def area(screen):
            l, t, right, bottom = screen.bounds
            return max(0, min(r, right) - max(x, l)) * max(0, min(b, bottom) - max(y, t))
        screen = max(screens, key=area)
        yield Surface(int(row[q.kCGWindowNumber]), int(row[q.kCGWindowOwnerPID]), (x, y, r, b), screen.scale,
                      f"{row.get(q.kCGWindowOwnerName, '')} · {row.get(q.kCGWindowName, '')}"[:90],
                      screen.display_id)


def unique_window(visible, pid, frame):
    """Join the accessibility frame to exactly one visible WindowServer ID."""
    matches = [w for w in visible if w.pid == pid and w.bounds == frame]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class Target:
    kind: str
    surfaces: tuple[Surface, ...]

    @property
    def requires_focus(self):
        return self.kind in ("window", "display")

    def __post_init__(self):
        if (not self.surfaces or self.kind not in ("window", "display", "desktop")
                or self.kind != "desktop" and len(self.surfaces) != 1):
            raise ValueError("select a capture target")
        for s in self.surfaces:
            rect(s.bounds)
            if (s.pid > 0) != (self.kind == "window") or s.identifier <= 0 or not 0 < s.scale <= 4:
                raise ValueError("invalid native surface")
        for i, a in enumerate(self.surfaces):
            for b in self.surfaces[:i]:
                if all(max(a.bounds[j], b.bounds[j]) < min(a.bounds[j+2], b.bounds[j+2]) for j in (0, 1)):
                    raise ValueError("overlapping displays")
        _, _, w, h = self.rect
        if min(w, h) < 2 or max(w, h) > 16384 or w*h > 33554432:
            raise ValueError("unsupported capture dimensions")

    @property
    def origin(self):
        return tuple(min(s.bounds[i] for s in self.surfaces) for i in (0, 1))

    @property
    def maps(self):
        # A common raster scale preserves shared edges across mixed-DPI displays.
        scale = 1 if len(self.surfaces) > 1 else self.surfaces[0].scale
        x, y = self.origin
        return tuple(DisplayMap(tuple(round((v - o) * scale)
                                      for v, o in zip(s.bounds, (x, y, x, y))), s.bounds)
                     for s in self.surfaces)

    @property
    def rect(self):
        return (0, 0, max(m.source[2] for m in self.maps), max(m.source[3] for m in self.maps))

    def bind(self, frame, monitors):
        return MappedBinding.from_displays(frame, monitors, self.maps)

    def validate(self, *, visible=None):
        if self.kind == "window":
            if self.surfaces[0] not in (windows() if visible is None else visible):
                raise TargetChanged("window moved, minimized or closed")
        else:
            current = displays()
            changed = self.surfaces != current if self.kind == "desktop" else self.surfaces[0] not in current
            if changed:
                raise TargetChanged("display layout changed")


class FrameMaps:
    """One immutable picker selection per grant. Never rebind an old reference."""

    def __init__(self, target, capacity=8192):
        self.target = target
        self._maps = target.maps
        self.layout = tuple(m.source for m in self._maps)
        self._capacity = capacity
        self._frames = OrderedDict()
        self._lock = Lock()
        self._stamp = (target.kind, uuid4().hex, tuple(
            (s.identifier, s.pid, s.bounds, s.display_id or "unknown") for s in target.surfaces))

    def scope(self):
        # Read on the media thread. Only the picker and local monitoring touch Quartz.
        with self._lock:
            return self._stamp

    def invalidate(self):
        with self._lock:
            self._stamp = ()
            self._frames.clear()

    def remember(self, frame):
        with self._lock:
            if not self._stamp:
                raise TargetChanged
            self._frames[frame] = self._maps
            if len(self._frames) > self._capacity:
                self._frames.popitem(last=False)

    def maps_for(self, frame):
        with self._lock:
            if frame not in self._frames:
                raise ValueError("unknown or expired macOS capture")
            return self._frames[frame]

    def binding(self, frame):
        return MappedBinding.from_displays(frame, self.layout, self.maps_for(frame))
