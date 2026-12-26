"""Exact transformation shared by the scheduler and retained, unexpanded history."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Edit:
    kind: str = "thinking"
    closure: tuple[int, ...] = ()
    notice: tuple[int, ...] = ()
    tail: int = 0

    @property
    def shift(self) -> int:
        """All images precede the optional notice. A public cut removes </think>."""
        return 0 if self.kind == "thinking" else len(self.closure) - 1

    def apply(self, ids) -> tuple[int, ...]:
        if self.kind == "thinking":
            return tuple(ids)
        if self.tail < 0 or self.tail >= len(ids) - 1:
            raise ValueError("invalid suffix boundary")
        split = len(ids) - self.tail
        return self.closure + tuple(ids[1:split]) + self.notice + tuple(ids[split:])
