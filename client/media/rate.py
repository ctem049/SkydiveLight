"""Per-video adaptation. Count decoded frames, never source sequence gaps."""

from dataclasses import dataclass
from typing import Protocol

SECOND = 1_000_000_000
_DELAYS = ("media_rtt", "control_rtt", "ready_roundtrip")


class Feedback(Protocol):
    sent: int
    ready: int | None
    gaps: int
    queued_bytes: int
    # Measured locally, from sending an exact frame to its decode report.
    ready_roundtrip_ns: int | None
    control_rtt_ns: int | None
    media_rtt_ns: int | None
    awaiting_ready_ns: int | None


@dataclass(frozen=True, slots=True)
class Rate:
    fps: int
    bitrate: int


@dataclass(frozen=True, slots=True)
class VideoStatus:
    codec: str
    fallback: str
    fps: int
    bitrate: int
    level: int
    reason: str
    skipped: int


class Adaptation:
    """One step per congested second. Require six healthy seconds to step up."""

    def __init__(self, fps, bitrate):
        self.rates = tuple(Rate(min(fps, cap), max(1, bitrate * percent // 100))
                           for cap, percent in ((fps, 100), (15, 42), (10, 20), (6, 10)))
        self.level = self.skipped = 0
        self.reason = "initial"
        self._start = self._baseline = None
        self._floors = {}
        self._slow = {}
        self._healthy = self._busy = self._samples = 0
        self._due = None

    @property
    def rate(self):
        return self.rates[self.level]

    def update(self, now: int, sample: Feedback):
        if self._start is None:
            self._start, self._baseline = now, sample
        self._samples += 1
        self._busy += sample.queued_bytes >= 32 * 1024
        # Three different paths. Never compare one channel to another's floor.
        for field in _DELAYS:
            elapsed = getattr(sample, field + "_ns", None)
            if elapsed is not None and elapsed >= 0:
                floor = self._floors[field] = min(self._floors.get(field, elapsed), elapsed)
                if elapsed > floor + 120_000_000:
                    self._slow[field] = self._slow.get(field, 0) + 1
        if now - self._start < SECOND:
            return

        before = self._baseline
        sent = sample.sent - before.sent
        ready = None if sample.ready is None or before.ready is None else sample.ready - before.ready
        # A cumulative sent-minus-ready deficit survives permanent losses.
        # Compare interval deltas, and never infer loss from skipped captures.
        reason = None
        if self._busy * 2 >= self._samples:
            reason = "backlog"
        elif sample.gaps > before.gaps:
            reason = "video_gap"
        elif ready is not None and sent >= 3 and sent - ready >= max(3, sent // 4):
            reason = "decode_deficit"
        elif sent and (getattr(sample, "awaiting_ready_ns", None) or 0) >= SECOND:
            reason = "awaiting_ready"
        elif sent:
            for field in _DELAYS:
                if self._slow.get(field, 0) * 2 >= self._samples and (field != "ready_roundtrip" or ready):
                    reason = field
                    break

        if reason:
            self._healthy = 0
            self.level = min(len(self.rates) - 1, self.level + 1)
            self.reason = reason
            self._due = None
        elif sent and (ready is None or ready > 0):
            self._healthy += now - self._start
            if self.level and self._healthy >= 6 * SECOND:
                self.level -= 1
                self.reason = "recovered"
                self._healthy = 0
                self._due = None
        else:
            self._healthy = 0
        self._start, self._baseline = now, sample
        self._samples = self._busy = 0
        self._slow.clear()

    def admit(self, captured_ns):
        if not self.level or self.rate.fps == self.rates[0].fps:
            return True
        step = SECOND // self.rate.fps
        if self._due is not None and captured_ns + step // 10 < self._due:
            self.skipped += 1
            return False
        if self._due is None or captured_ns >= self._due + step:
            self._due = captured_ns
        self._due += step
        return True
