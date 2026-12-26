"""Canonicalize the bounded literal vocabulary, including named timing options."""
from .literals import MAX_CALLS


def bind(names, args):
    """Only trailing arguments marked with a question mark can be omitted."""
    req = [name for name in names if not name.endswith("?")]
    keys = [n.rstrip("?") for n in names]
    if type(args) is not list or not len(req) <= len(args) <= len(keys):
        raise ValueError("wrong argument count")
    return dict(zip(keys, args))


def literal_text(value):
    if type(value) is not str or not value or "\0" in value or len(value.encode()) > 65536:
        raise ValueError("invalid text")
    return value


# Only top-level calls may create overlays. Keep group bodies on the input grammar.
_SHAPES = {"circle": 3, "ellipse": 4, "box": 4}
SHAPE_GUIDE = ("Use circle(cx,cy,r) or ellipse(cx,cy,rx,ry) with a center and positive radii, "
               "box(x1,y1,x2,y2) with opposite corners. All in integer image pixels.")


def desktop_calls(calls):
    """Lower explicit shapes before routing either a streamed suffix or a complete program."""
    for i, (name, args) in enumerate(calls):
        if name not in _SHAPES:
            continue
        opts = args[-1] if args and type(args[-1]) is dict else None
        coords = args if opts is None else args[:-1]
        if (len(coords) != _SHAPES[name] or any(type(v) is not int for v in coords)
                or (opts and set(opts) - {"text", "color", "persistent"})):
            raise ValueError("expected integer shape coordinates and optional style")
        if name == "box":
            points = [coords[:2], coords[2:]]
            shape = "box"
        else:
            cx, cy, rx = coords[:3]
            ry = rx if name == "circle" else coords[3]
            if min(rx, ry) <= 0:
                raise ValueError("expected positive radii")
            # Expand in the model's coordinate system. annotation() checks both
            # corners against the active image and maps each to the source once.
            points = [[cx - rx, cy - ry], [cx + rx, cy + ry]]
            shape = "circle"
        calls[i] = ("annotate", [dict(opts or {}, shape=shape, points=points)])
    return calls


_CLICK = ("click", ("x", "y"), ("relative", "mouseButton", "clickCount", "modifiers",
                                    "holdMs", "intervalMs"))
_CALLS = {
    "key": ("pressKey", ("key", "durationMs?"), ("durationMs", "repeat", "intervalMs")),
    "down": ("sendKeyEvent", ("key",), ()),
    "up": ("sendKeyEvent", ("key",), ()),
    "mouseDown": ("toggleMouse", ("mouseButton",), ()),
    "mouseUp": ("toggleMouse", ("mouseButton",), ()),
    "move": ("mouseMove", ("x", "y"), ("relative",)),
    "moveBy": ("mouseMoveRelative", ("dx", "dy"), ()),
    "click": _CLICK, "doubleClick": _CLICK, "rightClick": _CLICK, "middleClick": _CLICK,
    "drag": ("drag", ("fromX", "fromY", "toX", "toY", "durationMs?"),
             ("relative", "mouseButton", "modifiers", "durationMs", "path")),
    "scroll": ("scroll", ("x", "y", "deltaLinesX", "deltaLinesY"), ("relative",)),
    "delay": ("delay", ("ms",), ()),
    "release": ("releaseAll", (), ()),
}
_FIXED = {
    "down": {"direction": "down"},
    "up": {"direction": "up"},
    "mouseDown": {"direction": "down"},
    "mouseUp": {"direction": "up"},
    "doubleClick": {"clickCount": 2, "mouseButton": "left"},
    "rightClick": {"mouseButton": "right"},
    "middleClick": {"mouseButton": "middle"},
}
_OPTIONS = {
    "at": "offsetMs",
    "ms": "durationMs",
    "interval": "intervalMs",
    "button": "mouseButton",
    "count": "clickCount",
    "hold": "holdMs",
}


def _describe(name, args):
    """Keep validated model coordinates and key names. Never copy literal text or paths."""
    if name not in _CALLS:
        return "type" if name == "type" else "input"
    options = args[-1] if args and isinstance(args[-1], dict) else {}
    values = args[:-1] if args and isinstance(args[-1], dict) else args
    timing = {_OPTIONS.get(k, k): v for k, v in options.items()}
    parts = [str(v) if type(v) is int or (type(v) is str and v.isprintable() and len(v) <= 48)
             else "?" for v in values]
    for field, label in (("durationMs", "ms"), ("offsetMs", "at"), ("mouseButton", "button"),
                         ("holdMs", "hold"), ("repeat", "repeat"), ("clickCount", "count")):
        if field in timing:
            parts.append(f"{label}={timing[field]}")
    return f"{name}({','.join(parts)})"


def _members(calls):
    """Multi-key down/up expands to one device motion per key, in order."""
    for name, args in calls:
        if name in ("down", "up"):
            keys, options = (args[:-1], args[-1:]) if isinstance(args[-1], dict) else (args, [])
            for key in keys:
                yield _describe(name, [key, *options])
        else:
            yield _describe(name, args)


def input_summary(calls, start):
    """Use top-level step numbers even when overlays separate two device inputs."""
    labels = []
    for number, (name, args) in enumerate(calls, start + 1):
        if name in ("say", "annotate", "wait"):
            continue
        if name == "group":
            members = ", ".join(f"{i}={member}" for i, member in enumerate(_members(args), 1))
            title = f"group[{members}]"
        else:
            title = _describe(name, args)
        labels.append(f"step {number} {title}")
    text = " / ".join(labels)
    return text if len(text) <= 240 else text[:237] + "..."


def guidance(modifier, caps):
    lines = [
        "Desktop calls only, one per line, literal arguments. Use live video pixels.",
        f"key('{modifier}+s'), type('text'), move(x,y), click(x,y).",
    ]
    if not caps.timeline:
        return " ".join(lines)
    lines.extend([
        "Default key tap 35 ms. key('Up',250) releases automatically after 250 ms.",
        "doubleClick(x,y), rightClick(x,y), middleClick(x,y).",
        "drag(x1,y1,x2,y2,ms?) uses absolute start and end. moveBy(dx,dy) is relative, +right/+down.",
        "scroll(x,y,dx,dy) at absolute x,y takes -10 to 10 lines per axis, +left/+up. "
        "Example: scroll(80,50,0,-3) scrolls down.",
        "delay(ms) is local. release() alone ends active holds early.",
        "Optional last object: at (ms from motion group start), repeat (count) and interval (ms between taps) for key,",
        "button and modifiers (key array) for click/drag, hold (ms per press) and count for click, "
        "path (absolute intermediate points [[x,y],...]) for drag.",
        "Prefer a timing block for overlap: group(() => { key('w',1200); key('space',150,{at:300}); })",
    ])
    if caps.key_holds:
        lines.append("down('w') holds across turns until up('w') or interruption. "
                     "up can end a timed press early. Held lists show dispatch, not game "
                     "consumption. Never re-press a held key.")
    if caps.mouse_holds:
        lines.append("Move first. mouseDown('left'), mouseUp('left') act at the cursor and can span turns.")
    return "\n".join(lines)


def _operation(name, args):
    method, names, fields = _CALLS[name]
    options = args[-1] if args and isinstance(args[-1], dict) else None
    values = bind(names, args if options is None else args[:-1])
    values.update(_FIXED.get(name, {}))
    if name == "key":
        *modifiers, key = literal_text(values["key"]).split("+")
        values.update(key=key, modifiers=modifiers)
    allowed = (*fields, "offsetMs")
    for option, value in (options or {}).items():
        field = _OPTIONS.get(option, option)
        if field not in allowed or field in values:
            raise ValueError("unexpected or duplicate option")
        values[field] = value
    return method, values


def normalize(calls):
    out = []
    for name, args in calls:
        if name not in _CALLS:
            raise ValueError("unsupported desktop call")
        if name in ("down", "up") and len(args) > 1:
            keys, opts = (args[:-1], args[-1:]) if isinstance(args[-1], dict) else (args, [])
            for key in keys:
                out.append(_operation(name, [key, *opts]))
        else:
            out.append(_operation(name, args))
        if len(out) > MAX_CALLS:
            raise ValueError("action count")
    return out
