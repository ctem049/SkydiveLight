"""Replaceable model-facing tools. This layer never grants device permission."""

from copy import deepcopy
from dataclasses import dataclass
import json
from typing import Literal, Protocol, runtime_checkable

from inference.api import ToolFragment
from shared.events.overlay import (ANNOTATION_LIMIT, ANNOTATION_SECONDS, CAPTION_LIMIT, COLORS,
                                   LINE_POINTS, PINNED_LIMIT, PINNED_SECONDS, POINTS, valid_shape, valid_text)

from ..observation import View
from ..observation.live import to_source
from shared.actions import Operation


@dataclass(frozen=True)
class Tool:
    name: str
    channel: Literal["input", "overlay", "wait", "compound"]
    description: str
    properties: dict
    required: tuple[str, ...]
    streams: tuple[Literal["type", "say", "action"], ...] = ()

    def previews(self, options, policy):
        enabled = {"type": options.stream_type, "say": options.stream_say, "action": options.stream_actions}
        return tuple(k for k in self.streams if enabled[k] and policy.allows(self.name, k))

    def schema(self, *, persistent_marks):
        properties = deepcopy(self.properties)
        description = self.description
        if self.name == _ANNOTATE.name:
            if persistent_marks:
                description += (f" Use persistent=true for up to {PINNED_LIMIT} marks, each cleared automatically "
                                f"after {PINNED_SECONDS} seconds.")
            else:
                properties.pop("persistent", None)
        return {"type": "function", "function": {
            "name": self.name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(self.required), "additionalProperties": False}}}


@dataclass
class Prefix:
    text: str = ""
    delay_ms: int | None = None
    clear_modifiers: bool = False


@dataclass
class Program:
    """One public call, with zero or more already sealed device commands."""
    revision: int
    frame_seq: int
    generation: int
    source: str = ""
    count: int = 0
    steps: int = 0
    lanes: int = 0
    motion: bool = False
    last_input: str | None = None
    same_clock: bool = False
    failed: bool = False
    rejection: str = ""
    sealed: bool = False
    trailing_wait: bool = False


class ActionProtocol(Protocol):
    instruction: str
    wait_instruction: str
    caption_instruction: str
    tools: tuple[Tool, ...]

    def decode(self, fragment: ToolFragment, prefix: Prefix,
               view: View | None) -> list[Operation]: ...


_ANNOTATE = Tool("annotate", "overlay", f"Draw a temporary {ANNOTATION_SECONDS}-second overlay in image pixels. "
                 "Use start and tip for arrow, opposite corners for box or circle "
                 "(never center and size). Circle fits an oval inside those bounds. "
                 f"Use 2-{LINE_POINTS} points for line, one point plus text for label. Clear all marks with "
                 "shape clear and points [].",
                 {"shape": {"type": "string", "enum": list(POINTS)},
                  "points": {"type": "array", "maxItems": LINE_POINTS, "items": {
                      "type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
                  "color": {"type": "string", "enum": list(COLORS)},
                  "text": {"type": "string", "maxLength": ANNOTATION_LIMIT},
                  "persistent": {"type": "boolean"}}, ("shape", "points"))


@dataclass(frozen=True, slots=True)
class Route:
    """One lane of a validated call. Only the original ID crosses the CLI boundary."""
    event: ToolFragment
    index: int = 0
    operations: tuple[Operation, ...] | None = None
    prefix: Prefix | None = None
    summary: str = ""
    public_name: str = ""

    @property
    def key(self):
        return self.event.request_id, self.event.call_id, self.index


@runtime_checkable
class CompoundProtocol(ActionProtocol, Protocol):
    """Validate a complete plan or the next closed statement of a streamed plan."""
    lanes: dict[str, str]

    def describe(self, grant, options) -> str: ...

    def routes(self, f: ToolFragment, view: View | None, grant, options,
               prefix: Prefix, *, streams: tuple[str, ...], program: Program | None = None
               ) -> tuple[Route, ...]: ...


def available(grant, options):
    return {"input": grant.video and grant.input,
            "overlay": grant.video and grant.overlay and options.visual_replies,
            "wait": True, "compound": grant.video}


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate parameter")
    return dict(pairs)


def arguments(f):
    if f.phase != "commit" or type(f.arguments_json) is not str:
        raise ValueError("expected complete call")
    args = json.loads(f.arguments_json, object_pairs_hook=unique)
    if type(args) is not dict:
        raise ValueError("expected object")
    return args


def plain(f):
    if (f.stream is not None or f.offset != 0 or f.text or f.delay_ms is not None
            or type(f.offset) is not int or f.clear_modifiers is not False):
        raise ValueError("unexpected prefix")


def display_text(value, limit, *, partial=False):
    if not valid_text(value, limit):
        raise ValueError("invalid display text")
    if not value.strip():
        if partial:
            return False  # keep leading whitespace until the prefix becomes displayable
        raise ValueError("empty display text")
    return True


def annotation(args, view, limits):
    shape = args.get("shape")
    points = args.get("points")
    text = args.get("text", "")
    if (not valid_shape(shape, points, allow_clear=True) or set(args) - _ANNOTATE.properties.keys()
            or args.get("color", "mint") not in COLORS
            or type(args.get("persistent", False)) is not bool):
        raise ValueError("invalid annotation")
    if shape == "label" or "text" in args:
        display_text(text, min(limits.max_chars, ANNOTATION_LIMIT))
    if shape == "clear":
        return Operation("clear", {k: args[k] for k in ("persistent",) if k in args})
    mapped = []
    for p in points:
        if type(p) is not list or len(p) != 2:
            raise ValueError("expected [x, y]")
        mapped.append(list(to_source(view, *p)))
    if shape != "label" and all(p == points[0] for p in points):
        raise ValueError("empty stroke")
    if shape in ("box", "circle") and any(a == b for a, b in zip(*points)):
        raise ValueError("empty bounding rectangle")
    return Operation("ink", dict(args, points=mapped))


def text_delta(f, prefix, mode, limits, complete=None):
    delay = f.delay_ms
    clear = f.clear_modifiers
    if type(clear) is not bool or (clear and mode != "type"):
        raise ValueError("invalid modifier policy")
    if (f.stream not in (None, mode) or type(f.offset) is not int
            or not 0 <= f.offset <= len(prefix.text) or type(f.text) is not str
            or (delay is not None and (mode != "type" or type(delay) is not int
                                        or not 0 <= delay <= limits.max_type_delay_ms))):
        raise ValueError("invalid stream")
    if complete is None:
        if f.phase != "delta" or f.stream != mode or f.arguments_json is not None:
            raise ValueError("unconfirmed prefix")
        overlap = prefix.text[f.offset:f.offset + len(f.text)]
        if not f.text.startswith(overlap):
            raise ValueError("inconsistent prefix")
        full = prefix.text + f.text[len(overlap):]
    else:
        full = complete["text"]
        declared = complete.get("clearmodifiers", False)
        if (f.stream or prefix.text) and declared != clear:
            raise ValueError("modifier policy differs from command")
        clear = declared
        if (type(full) is not str or not full.startswith(prefix.text)
                or (f.text and full[f.offset:] != f.text)
                or (delay is not None and delay != complete.get("delay_ms", delay))):
            raise ValueError("inconsistent commit")
        delay = complete.get("delay_ms", delay)
    if prefix.text and prefix.clear_modifiers != clear:
        raise ValueError("modifier policy changed mid-stream")
    if len(full) > limits.max_chars or "\0" in full or (prefix.text and prefix.delay_ms != delay):
        raise ValueError("inconsistent delay or invalid text")
    start = len(prefix.text)
    if mode == "say":
        if not display_text(full, CAPTION_LIMIT, partial=complete is None):
            prefix.text = full
            return []
        if not prefix.text.strip():
            start = 0
    if mode == "type" and len(full.encode()) > limits.max_text_bytes:
        raise ValueError("typing byte limit")
    tail = full[start:]
    tail.encode("utf-8")
    prefix.text, prefix.delay_ms, prefix.clear_modifiers = full, delay, clear
    if not tail:
        return []
    args = dict(complete or {}, text=tail)
    if clear:
        args["clearmodifiers"] = True
    if delay is not None:
        args["delay_ms"] = delay
    return [Operation("caption" if mode == "say" else "type", args)]
