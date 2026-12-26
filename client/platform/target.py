"""Local-only identity for an explicitly selected capture target."""
from collections.abc import Callable
from dataclasses import dataclass, field


def _valid(value):
    if type(value) is tuple:
        return bool(value) and all(_valid(v) for v in value)
    return type(value) is int or type(value) is str and bool(value)


@dataclass(frozen=True, slots=True)
class TargetIdentity:
    """Bind a local picker selection. Never put the stamp or its reader on the wire."""
    read: Callable[[], tuple] = field(repr=False)
    stamp: tuple = field(init=False, repr=False)

    def __post_init__(self):
        initial = self.read()
        if type(initial) is not tuple or not _valid(initial):
            raise ValueError("a stable local target identity is required")
        object.__setattr__(self, "stamp", initial)

    def check(self):
        try:
            current = self.read()
        except OSError as exc:
            raise PermissionError("cannot verify capture target") from exc
        if not _valid(current) or current != self.stamp:
            raise PermissionError("selected capture target changed")
        return self.stamp
