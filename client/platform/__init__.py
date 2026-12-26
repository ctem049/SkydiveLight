"""Platform-specific factories bind capture, encoders and authorized input."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from shared.protocol.desktop import DesktopOffer, DesktopProfile

from ..capture import Capture
from ..input import Executor, InputLimits, InputOptions, Rect
from ..media import Encoder
from .capabilities import BackendCapabilities

T = TypeVar("T")


class TransientCaptureError(OSError):
    """A recoverable device failure. Never used for loss of target or authority."""


class UnexpectedVideoEnd(TransientCaptureError):
    """A live video producer returned without being asked to stop."""


class Controls(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Desktop(Generic[T]):
    """A single grant's devices. Platform hooks are explicit, never inferred from hardware."""
    capture: Capture[T]
    encoder: Encoder[T]
    input: Executor

    controls: Callable[[Callable[[str], None]], Controls]
    join: Callable[[float], bool] | None = None
    minimized: Callable[[], bool] | None = None
    prepare: Callable[[], Awaitable[None]] | None = None
    # Optional constant-time comparison of a local identity stamp before publication.
    check_target: Callable[[], object] | None = None


class DesktopBackend(Protocol[T]):
    """Resolve local geometry before creating devices. Never transmit local identifiers."""
    def capabilities(self) -> BackendCapabilities: ...
    def layout(self) -> tuple[Rect, ...]: ...
    def describe(self, options: InputOptions) -> DesktopProfile: ...
    def open(self, offer: DesktopOffer, options: InputOptions, limits: InputLimits) -> Desktop[T]: ...
