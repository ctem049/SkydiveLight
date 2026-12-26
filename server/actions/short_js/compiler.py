"""Translate complete literals to source pixels. Never transmit the program."""
from shared.actions import Operation
from shared.actions.keys import ALL_MODIFIERS, canonical_key
from shared.actions.timed import BUTTONS, Motion, integer, validate_batch
from ...observation.live import to_source
from .syntax import normalize


def compile_input(calls, view, platform, capabilities):
    """Only compile operations the peer explicitly supports. Never discard timing options."""
    normalized = normalize(calls)
    motions = tuple(compile_one(name, values, view, platform) for name, values in normalized)
    validate_batch(motions, platform, capabilities.extra_keys)
    if capabilities.timeline:
        capabilities.require(motions)
        return [Operation("timeline", {"motions": motions})]
    return [_ordinary(name, args, motion) for (name, args), motion in zip(normalized, motions)]


def _ordinary(name, args, motion):
    if name == "pressKey" and set(args) == {"key", "modifiers"}:
        return Operation("key", {"chords": [list(motion.keys)]})
    if name in ("click", "mouseMove") and set(args) == {"x", "y"}:
        (x, y), = motion.points
        return Operation("click" if name == "click" else "mousemove", {"x": x, "y": y})
    raise ValueError("timed input unavailable")


def compile_one(method, params, view, platform):
    p = params.copy()

    def key(token):
        if type(token) is not str:
            raise ValueError("invalid key")
        if platform == "windows" and token.lower() in {"super_l", "super_r", "win", "windows", "meta"}:
            raise ValueError("Windows key unavailable")
        result = canonical_key(token, platform)
        if not result:
            raise ValueError("unknown key")
        return result.lower() if len(result) == 1 else result

    def point(pair):
        if type(pair) not in (list, tuple) or len(pair) != 2:
            raise ValueError("expected model point")
        return to_source(view, *pair)

    offset = integer(p.pop("offsetMs")) if "offsetMs" in p else None
    if p.pop("relative", False) is not False:
        raise ValueError("expected absolute image coordinates")
    if method in ("click", "mouseMove"):
        p["point"] = [p.pop("x"), p.pop("y")]
    if method == "drag":
        for side in ("from", "to"):
            p[side] = [p.pop(side + "X"), p.pop(side + "Y")]
    if method == "mouseMoveRelative":
        delta = []
        for axis, source, content in (("dx", view.region.width, view.content.width),
                                      ("dy", view.region.height, view.content.height)):
            d = integer(p[axis], -16384, 16384)
            delta.append(integer(round(d * source / content), -16384, 16384))
        return Motion("relative", delta=tuple(delta), offset=offset)
    if method == "releaseAll":
        return Motion("release", offset=offset)
    if method == "delay":
        return Motion("delay", duration=integer(p["ms"]), offset=offset)
    if method == "mouseMove":
        return Motion("move", points=(point(p["point"]),), offset=offset)
    if method == "scroll":
        delta = tuple(integer(p[k], -10, 10) for k in ("deltaLinesX", "deltaLinesY"))
        if delta == (0, 0):
            raise ValueError("empty scroll")
        return Motion("scroll", points=(point([p["x"], p["y"]]),), delta=delta, offset=offset)

    modifiers = p.get("modifiers", [])
    if type(modifiers) is not list or len(modifiers) > 6:
        raise ValueError("invalid modifiers")
    mods = tuple(key(k) for k in modifiers)
    if method != "pressKey" and not set(mods) <= ALL_MODIFIERS:
        raise ValueError("invalid chord")
    if "key" in p:
        control = key(p["key"])
    else:
        button = p.get("mouseButton", "left")
        if type(button) is not str or button not in BUTTONS:
            raise ValueError("invalid button")
        control = BUTTONS[button]
    keys = (*mods, control)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    if "direction" in p:
        if p["direction"] not in ("down", "up"):
            raise ValueError("invalid direction")
        return Motion(p["direction"], keys, offset=offset)
    if method == "drag":
        path = p.get("path", [])
        if not isinstance(path, list) or len(path) > 62:
            raise ValueError("invalid drag path")
        points = tuple(point(x) for x in [p["from"], *path, p["to"]])
        return Motion(
            "drag", keys, points, duration=integer(p.get("durationMs", 400), 1), offset=offset
        )
    if method == "click":
        return Motion(
            "tap",
            keys,
            (point(p["point"]),),
            duration=integer(p.get("holdMs", 0), 0, 5000),
            repeat=integer(p.get("clickCount", 1), 1, 40),
            interval=integer(p.get("intervalMs", 50), 0, 5000),
            offset=offset,
        )
    if method != "pressKey":
        raise ValueError("invalid keyboard method")
    return Motion(
        "tap",
        keys,
        duration=integer(p.get("durationMs", 35), 1),
        repeat=integer(p.get("repeat", 1), 1, 40),
        interval=integer(p.get("intervalMs", 12), 0, 5000),
        offset=offset,
    )
