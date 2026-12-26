"""A local timeline. An event has a due time, a stable order, and an owner token."""

from dataclasses import dataclass, field

from shared.actions.keys import guard_shortcut
from shared.actions.timed import MAX_SPAN_MS, MAX_EVENTS


@dataclass(order=True, frozen=True, slots=True)
class Step:
    due: int
    order: int
    batch: int = field(compare=False)
    index: int = field(compare=False)
    verb: str = field(compare=False)
    args: tuple = field(compare=False)
    owner: tuple | None = field(compare=False, default=None)
    group: int = field(compare=False, default=0)
    explicit: bool = field(compare=False, default=False)


def interpolate(points, duration):
    """Preserve waypoints and interpolate long straight segments at up to ~60 Hz."""
    start = 0
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(points, points[1:]), 1):
        end = round(duration * i / (len(points) - 1))
        count = max(1, min(120, round((end - start) / 16)))
        for j in range(1, count + 1):
            yield (
                start + round((end - start) * j / count),
                (round(x0 + (x1 - x0) * j / count), round(y0 + (y1 - y0) * j / count)),
            )
        start = end


def expand(program, batch, origin, *, tap_ms=0):
    """Offsets are relative to this call. Unannotated operations run serially within it."""
    steps = []
    cursor = 0

    def emit(t, verb, args=(), owner=None):
        if len(steps) >= MAX_EVENTS or t > MAX_SPAN_MS:
            raise ValueError("action budget exceeded")
        steps.append(
            Step(
                origin + t * 1_000_000,
                batch * MAX_EVENTS + len(steps),
                batch,
                index,
                verb,
                args,
                owner, group, explicit,
            )
        )

    # An offset is local to one motion group. A type operation is an ordered
    # boundary, including for motions with explicit offsets after the text.
    index = -1
    for group, operation in enumerate(program):
        explicit = False
        if operation.name == "type":
            index += 1
            emit(cursor, "type", (operation,))
            continue
        base = cursor
        for act in operation.motions:
            index += 1
            explicit = act.offset is not None
            t = base + act.offset if explicit else cursor
            for rep in range(act.repeat):
                if rep:
                    t += act.interval
                if act.points:
                    emit(t, "move", act.points[0])
                if act.kind in ("tap", "drag"):
                    owner = (batch, index, rep)
                    for key in act.keys:
                        emit(t, "down", (key,), owner)
                    if act.kind == "drag":
                        for delta, point in interpolate(act.points, act.duration):
                            emit(t + delta, "move", point, owner)
                    t += max(act.duration, tap_ms)
                    for key in reversed(act.keys):
                        emit(t, "up", (key,), owner)
                elif act.kind in ("down", "up"):
                    emit(t, act.kind, act.keys)
                elif act.kind == "scroll":
                    for amount, neg, pos in zip(
                        act.delta, ("right", "down"), ("left", "up")
                    ):
                        for _ in range(abs(amount)):
                            emit(t, "scroll", (pos if amount > 0 else neg,))
                elif act.kind == "relative":
                    emit(t, "relative", act.delta)
                elif act.kind == "delay":
                    t += act.duration
                    emit(t, "delay")
                elif act.kind == "release":
                    emit(t, "release")
                elif act.kind != "move":
                    raise ValueError("unknown action")
            cursor = max(t, cursor)
    return steps


def transition(held, step):
    """Shared dry-run/execution rules. A timer can only unlock its own down."""

    if step.verb == "release":
        held.clear()
    if step.verb == "down":
        (key,) = step.args
        if key in held:
            raise ValueError("control already held")
        guard_shortcut(held, {key})
        held[key] = step.owner
    if step.verb == "up":
        (key,) = step.args
        if step.owner is not None and held.get(key) != step.owner:
            return False
        if key not in held:
            raise ValueError("control not held by this session")
        del held[key]
    if step.verb == "move" and step.owner and step.owner not in held.values():
        return False
    return True
