"""Bounded timed primitives, independent of tool language and native key codes."""
from dataclasses import asdict, dataclass, replace

from .keys import allowed_keys, ALL_MODIFIERS


BUTTONS = {"left": "button1", "middle": "button2", "right": "button3"}
MAX_EVENTS = 8192
MAX_SPAN_MS = 60000


def integer(value, low=0, high=30000):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("integer outside action budget")
    return value


def _check_vectors(keys, points, delta, container):
    """Bound arrays before converting wire lists or using compiler tuples."""
    if (type(keys) is not container or len(keys) > 7
            or type(points) is not container or len(points) > 64
            or any(type(p) is not container or len(p) != 2 for p in points)
            or type(delta) is not container or len(delta) != 2):
        raise ValueError("invalid motion arguments")


@dataclass(frozen=True, slots=True)
class Motion:
    kind: str
    keys: tuple[str, ...] = ()
    points: tuple[tuple[int, int], ...] = ()
    delta: tuple[int, int] = (0, 0)
    duration: int = 0
    repeat: int = 1
    interval: int = 0
    offset: int | None = None

    @property
    def span_ms(self):
        return self.duration * self.repeat + self.interval * (self.repeat - 1)

    @property
    def control(self):
        token, = self.keys
        return int(token[-1]) if token.startswith("button") else token

    def payload(self):
        return asdict(self)

    @classmethod
    def from_payload(cls, value):
        """Restore the immutable representation. Both forms go through validate_batch."""
        if type(value) is not dict or set(value) != set(cls.__slots__):
            raise ValueError("invalid motion")
        keys, points, delta = value["keys"], value["points"], value["delta"]
        _check_vectors(keys, points, delta, list)
        return cls(**dict(value, keys=tuple(keys), points=tuple(map(tuple, points)), delta=tuple(delta)))

    def map_points(self, point):
        if not self.points:
            return self
        mapped = tuple(point(*p) for p in self.points)
        return self if self.points == mapped else replace(self, points=mapped)

    def validate(self, platform, extra_keys=()):
        _check_vectors(self.keys, self.points, self.delta, tuple)
        for axis in self.delta:
            integer(axis, -16384, 16384)
        integer(self.repeat, 1, 40)
        integer(self.duration)
        integer(self.interval, 0, 5000)
        if self.offset is not None:
            integer(self.offset)
        k, keys, points = self.kind, self.keys, self.points
        if k not in ("down", "up", "tap", "drag", "move", "relative", "delay", "scroll", "release"):
            raise ValueError("unknown motion")
        buttons = set(BUTTONS.values())
        if (any(type(key) is not str for key in keys) or len(set(keys)) != len(keys)
                or not set(keys) <= allowed_keys(platform, extra_keys) | buttons):
            raise ValueError("invalid key")
        if k in ("down", "up"):
            if len(keys) != 1 or points:
                raise ValueError("invalid explicit edge")
        elif k in ("tap", "drag"):
            if not keys or set(keys[:-1]) & buttons:
                raise ValueError("invalid chord")
            if keys[-1] in buttons:
                if not set(keys[:-1]) <= ALL_MODIFIERS:
                    raise ValueError("invalid pointer modifiers")
                if k == "drag":
                    if not 2 <= len(points) <= 64 or not self.duration:
                        raise ValueError("invalid drag")
                elif len(points) != 1 or self.duration > 5000:
                    raise ValueError("invalid click")
            elif points or k == "drag" or self.duration < 1:
                raise ValueError("invalid key press")
        elif keys or len(points) != int(k in ("move", "scroll")):
            raise ValueError("invalid pointer action")
        if k == "scroll" and not 1 <= max(map(abs, self.delta)) <= 10:
            raise ValueError("invalid scroll")
        if k not in ("relative", "scroll") and self.delta != (0, 0):
            raise ValueError("invalid delta")
        if k not in ("tap", "drag", "delay") and self.duration:
            raise ValueError("unexpected duration")
        if k != "tap" and (self.repeat != 1 or self.interval):
            raise ValueError("unexpected repetition")


def validate_batch(actions, platform, extra_keys=()):
    if not 1 <= len(actions) <= 48:
        raise ValueError("invalid action count")
    end = events = 0
    for act in actions:
        act.validate(platform, extra_keys)
        if act.kind == "release" and (len(actions) != 1 or act.offset is not None):
            raise ValueError("release must stand alone")
        start = end if act.offset is None else act.offset
        end = max(end, start + act.span_ms)
        events += act.repeat * (max(1, 2 * len(act.keys)) + len(act.points))
        if events > MAX_EVENTS or end > MAX_SPAN_MS:
            raise ValueError("motion budget exceeded")
