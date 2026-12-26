"""Device-native capture. T can be a GPU texture or CPU buffer."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, TypeVar

from shared.events import FrameRef, Grant

from .. import Rect

T = TypeVar("T", covariant=True)

DEFAULT_FPS = 30

# PCM16 mono at the native capture boundary. One block yields one Opus packet.
PCM_RATE = 48_000
BLOCK_MS = 20
BLOCK_NS = BLOCK_MS * 1_000_000
BLOCK_SAMPLES = PCM_RATE * BLOCK_MS // 1000
BLOCK_BYTES = BLOCK_SAMPLES * 2


@dataclass(frozen=True, slots=True)
class BgraFrame:
    """Packed top-down BGRA, no padding. Physical desktop edges, right/bottom exclusive."""

    data: bytes
    rect: Rect

    def __post_init__(self):
        left, top, right, bottom = self.rect
        if (not isinstance(self.data, bytes) or right <= left or bottom <= top or
                len(self.data) != (right - left) * (bottom - top) * 4):
            raise ValueError("BGRA bytes do not match capture bounds")


class PcmBlock(bytes):
    """PCM with an optional source slot number that survives queue eviction."""

    def __new__(cls, data: bytes, seq: int, discontinuity: int = 0):
        if type(discontinuity) is not int or not 0 <= discontinuity <= 7:
            raise ValueError("invalid capture discontinuity mask")
        block = super().__new__(cls, data)
        block.seq = seq
        block.discontinuity = discontinuity
        return block


class Capture(Protocol[T]):
    def frames(self, grant: Grant) -> AsyncIterator[tuple[FrameRef, T]]: ...
    def rect_for(self, frame: FrameRef) -> Rect | None:
        """Physical bounds recorded for this capture. Never substitute newer geometry."""
        ...
    def stop(self) -> None:
        """Stop device acquisition immediately and release resources locally."""
        ...


class AudioCapture(Protocol):
    """An optional track on the same physical source, stopped independently."""
    def samples(self, grant: Grant) -> AsyncIterator[tuple[int, bytes]]:
        """Timestamped PCM at the negotiated sample format, only while audio is granted."""
        ...
    def stop_audio(self) -> None:
        """End the current samples stream without interrupting video."""
        ...


def audio_source(source) -> AudioCapture:
    if not all(callable(getattr(source, method, None)) for method in ("samples", "stop_audio")):
        raise TypeError("audio grant requires samples and independent stop_audio")
    return source
