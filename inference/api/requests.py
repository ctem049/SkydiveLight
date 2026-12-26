"""The caller owns conversation history, image selection and authorization."""

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class ObservationWindow:
    """Monotonic times in the serving host's clock. The Harness chooses the actual input."""

    due_ns: int
    deadline_ns: int

    @classmethod
    def since(cls, previous_ns: int, *, hz: float, changed: bool,
              speech_pending: bool = False) -> "ObservationWindow":
        """Anchor to the previous applied image, never to completion of rendering."""
        if type(previous_ns) is not int or previous_ns < 0:
            raise ValueError("expected an observation timestamp")
        if type(hz) not in (int, float) or not 0 < hz <= 1e9 or not isfinite(1e9 / hz):
            raise ValueError("expected a positive frequency representable in nanoseconds")
        if type(changed) is not bool or type(speech_pending) is not bool:
            raise ValueError("observation flags must be boolean")
        period = round(1e9 / hz)
        deadline = previous_ns + 2 * period
        if deadline >= 2**63:
            raise ValueError("observation deadline out of range")
        return cls(previous_ns + period if changed or speech_pending else deadline, deadline)


@dataclass(frozen=True, slots=True)
class Capabilities:
    """Missing capabilities must be refused before a dependent operation is issued."""

    append_while_thinking: bool
    reset_on_frame: bool
    parsed_events: bool = False
    early_tool_commit: bool = False
    stream_type: bool = False
    stream_say: bool = False
    interrupt_public_output: bool = False
    prefill_handoff: bool = False
    model_id: str | None = None
    history_resume: bool = False
    reasoning_effort: str | None = None
    stream_actions: bool = False
    continuous: bool = False
    vision_prefetch: bool = False


@dataclass(frozen=True, slots=True)
class RGB:
    """An immutable, already aligned model image. Coordinates stay with the caller."""

    MAX_PIXELS: ClassVar[int] = 8388608
    seq: int
    width: int
    height: int
    pixels: bytes = field(repr=False)
    _digest: bytes = field(init=False, repr=False, compare=False, default=b"")

    def __post_init__(self):
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("invalid frame sequence")
        if not all(type(n) is int and 128 <= n <= 8192 and n % 32 == 0
                   for n in (self.width, self.height)):
            raise ValueError("expected a model grid aligned to 32 pixels")
        area = self.width * self.height
        if (not 65536 <= area <= self.MAX_PIXELS or type(self.pixels) is not bytes
                or len(self.pixels) != area * 3):
            raise ValueError("invalid packed RGB image")

    def cache_key(self, salt: str) -> str:
        # Immutable input. Compute on the renderer's worker once, not once per turn.
        if not self._digest:
            object.__setattr__(self, "_digest", sha256(self.pixels).digest())
        digest = sha256(f"{salt}/{self.width}/{self.height}/".encode())
        digest.update(self._digest)
        return digest.hexdigest()

    def resequence(self, seq: int) -> "RGB":
        """A fresh observation with verified, immutable, byte-identical pixels."""
        image = RGB(seq, self.width, self.height, self.pixels)
        object.__setattr__(image, "_digest", self._digest)
        return image


def check_update(previous, text, image, deadline_ns):
    """Validate before enqueue, both in the local engine and at the IPC sender."""
    if not isinstance(text, str) or (image is None and not text.strip()):
        raise ValueError("empty update")
    if deadline_ns is not None and (
        image is None or type(deadline_ns) is not int or not 0 < deadline_ns < 2**63
    ):
        raise ValueError("a timed observation requires an image and a monotonic deadline")
    if image is not None and (not isinstance(image, RGB) or
                              (previous is not None and image.seq <= previous)):
        raise ValueError("stale or invalid image")
    return image.seq if image is not None else previous
