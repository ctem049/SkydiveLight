"""OS execution boundary. Check local authority at every safe sub-operation."""

from collections.abc import AsyncIterator
from typing import Protocol

from shared.events import Action, ActionProgress, Control, FrameRef, Receipt

from .contract import AuthorizedDevice, BatchDevice, Device, InputLimits, InputOptions, Rect, Refused, Uncertain
from .executor import InputExecutor
from .observations import InputObservation


class Executor(Protocol):
    def bind(self, frame: FrameRef, monitors: tuple[Rect, ...]) -> bool:
        """Register the physical source geometry of a sent frame."""
        ...

    def submit(self, action: Action) -> None:
        """Check epoch, generation, target and permission before accepting. No visual wait."""
        ...

    def receipts(self) -> AsyncIterator[Receipt | ActionProgress]: ...

    def video_gap(self, through_seq: int) -> None:
        """Reject stale decisions and release their holds without stopping fresh work."""
        ...

    def stop(self, control: Control) -> None:
        """Invalidate queued work and release only keys/buttons pressed by this client."""
        ...

    async def aclose(self) -> None:
        """Revoke the grant and wait for device cleanup."""
        ...


__all__ = ("Executor", "AuthorizedDevice", "BatchDevice", "Device", "InputExecutor", "InputLimits", "InputObservation", "InputOptions", "Refused", "Uncertain")
