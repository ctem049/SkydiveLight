"""Compile untrusted operation fields to immutable input, once at each endpoint."""
from collections.abc import Callable
from dataclasses import dataclass, field

from . import ActionPlan, Operation
from .capabilities import InputCapabilities
from .keys import DESKTOP_KEYS, allowed_keys
from .timed import Motion, integer, validate_batch

Point = tuple[int, int]
MapPoint = Callable[[int, int], Point]
Control = str | int


@dataclass(frozen=True, slots=True)
class Command:
    name: str
    batch_start: bool = field(default=False, kw_only=True)

    @property
    def edge(self) -> Control | None:
        return None

    @property
    def count(self):
        return 1


@dataclass(frozen=True, slots=True)
class Keys(Command):
    chords: tuple[tuple[str, ...], ...]
    repeat: int = 1
    delay_ms: int | None = None
    clearmodifiers: bool = False

    @property
    def edge(self):
        return self.chords[0][0] if self.name != "key" else None


@dataclass(frozen=True, slots=True)
class Pointer(Command):
    button: int | None = None
    point: Point | None = None
    repeat: int = 1
    delay_ms: int | None = None

    @property
    def edge(self):
        return self.button if self.name in ("mousedown", "mouseup") else None


@dataclass(frozen=True, slots=True)
class Scroll(Command):
    direction: str
    repeat: int = 1
    delay_ms: int | None = None


@dataclass(frozen=True, slots=True)
class Text(Command):
    text: str
    delay_ms: int | None = None
    clearmodifiers: bool = False
    allow_paste: bool = False


@dataclass(frozen=True, slots=True)
class Timeline(Command):
    motions: tuple[Motion, ...]

    @property
    def count(self):
        return len(self.motions)


def _chord(group, allowed):
    if type(group) is not list or not 1 <= len(group) <= len(DESKTOP_KEYS):
        raise ValueError("chord length")
    if any(type(k) is not str for k in group):
        raise ValueError("invalid key")
    chord = tuple(k.lower() if len(k) == 1 and k.isascii() else k for k in group)
    if not set(chord) <= allowed:
        raise ValueError("key outside the desktop grant")
    if len(set(chord)) != len(chord):
        raise ValueError("duplicated physical key")
    return chord


def _ordinary(op: Operation, platform: str, point: MapPoint, *, seal: bool, extra_keys=()) -> Command:
    name, args = op.name, op.args
    repeated = ("repeat", "delay_ms")

    def check(required, optional=()):
        if not set(required) <= args.keys() or args.keys() - set(required) - set(optional):
            raise ValueError("unexpected input arguments")

    for flag in ("clearmodifiers", "allow_paste"):
        if flag in args and type(args[flag]) is not bool:
            raise ValueError("expected boolean")
    if "delay_ms" in args:
        integer(args["delay_ms"], 0, 100 if name == "type" else 500)
    if "repeat" in args:
        integer(args["repeat"], 1, 40)
    if name in ("key", "keydown", "keyup"):
        check(("chords",), (*repeated, "clearmodifiers") if name == "key" else ())
        groups = args["chords"]
        if type(groups) is not list or not 1 <= len(groups) <= 60:
            raise ValueError("chord count")
        allowed = allowed_keys(platform, extra_keys)
        chords = tuple(_chord(group, allowed) for group in groups)
        if name != "key" and (len(chords) != 1 or len(chords[0]) != 1):
            raise ValueError("single edge required")
        return Keys(name, chords, args.get("repeat", 1), args.get("delay_ms"),
                    args.get("clearmodifiers", False), batch_start=op.batch_start)
    if name == "mousemove" or (name == "click" and "x" in args):
        check(("x", "y"))
        return Pointer(name, 1 if name == "click" else None, point(args["x"], args["y"]),
                       batch_start=op.batch_start)
    if name in ("mousedown", "mouseup", "click"):
        check(("button",), repeated if name == "click" else ())
        integer(args["button"], 1, 3)
        return Pointer(name, **args, batch_start=op.batch_start)
    if name == "scroll":
        check(("direction",), repeated)
        if args["direction"] not in ("up", "down", "left", "right"):
            raise ValueError("invalid scroll direction")
        return Scroll(name, **args, batch_start=op.batch_start)
    if name == "type":
        check(("text",), ("delay_ms", "clearmodifiers", "allow_paste"))
        text = args["text"]
        if (type(text) is not str or (not text and not seal) or len(text) > 65536
                or "\0" in text or len(text.encode("utf-8")) > 100000):
            raise ValueError("invalid text")
        return Text(name, **args, batch_start=op.batch_start)
    raise ValueError("unsupported operation")


def _motions(args, platform, point, extra_keys):
    if set(args) != {"motions"} or type(args["motions"]) not in (list, tuple):
        raise ValueError("invalid motion list")
    raw = args["motions"]
    if not 1 <= len(raw) <= 48:
        raise ValueError("invalid motion count")
    motions = raw if type(raw) is tuple else tuple(Motion.from_payload(m) for m in raw)
    if any(type(m) is not Motion for m in motions):
        raise ValueError("invalid compiled motion")
    validate_batch(motions, platform, extra_keys)
    return tuple(m.map_points(point) for m in motions)


def bind(plan: ActionPlan, capabilities: InputCapabilities, platform: str, point: MapPoint,
         *, phase: str, compound: bool) -> tuple[Command, ...]:
    """Validate the whole program before the caller publishes or enqueues any part."""
    ops = plan.operations
    if any(op.name == "timeline" for op in ops):
        if phase not in ("single", "commit") or any(
                op.batch_start or op.name not in ("type", "timeline") for op in ops):
            raise ValueError("invalid timed program")
    commands = []
    for op in ops:
        if op.name == "timeline":
            motions = _motions(op.args, platform, point, capabilities.extra_keys)
            capabilities.require(motions)
            if len(ops) > 1 and any(m.kind == "release" for m in motions):
                raise ValueError("release must stand alone")
            commands.append(Timeline(op.name, motions))
            continue
        seal = compound and not commands and phase == "commit" and op.name == "type"
        step = _ordinary(op, platform, point, seal=seal, extra_keys=capabilities.extra_keys)
        if isinstance(step, Text) and step.allow_paste:
            if not capabilities.type_paste or (compound and not seal):
                raise ValueError("paste not negotiated for this text")
        commands.append(step)
    return tuple(commands)
