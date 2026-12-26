"""Translate hardware ticks into the client's monotonic nanosecond domain."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CaptureClock:
    """Anchor simultaneous device and perf_counter_ns samples once per clock epoch.

    Share an anchor across tracks only when their clocks really are identical.
    Supply the timestamp of acquisition, never the time a queued frame is read.
    """
    anchor_ticks: int
    anchor_ns: int
    ticks_per_second: int

    def __post_init__(self):
        if any(type(v) is not int for v in (self.anchor_ticks, self.anchor_ns, self.ticks_per_second)):
            raise TypeError("expected integer capture clock samples")
        if self.ticks_per_second <= 0 or self.anchor_ns < 0:
            raise ValueError("invalid capture clock")

    def at(self, ticks: int, *, now_ns: int) -> int:
        if type(ticks) is not int or type(now_ns) is not int:
            raise TypeError("expected integer timestamps")
        ns = self.anchor_ns + (ticks - self.anchor_ticks) * 1_000_000_000 // self.ticks_per_second
        if not 0 <= ns <= min(now_ns, 2**63 - 1):
            raise ValueError("capture outside local clock domain")
        return ns
