"""Encoders own buffer lifetime. They preserve frame identity even when frames drop."""

from collections.abc import AsyncIterator, Callable
from typing import Protocol, TypeVar

from shared.events import Audio, FrameRef, Scope, Video

from .rate import Feedback, VideoStatus

T = TypeVar("T", contravariant=True)


class TransientEncodeError(RuntimeError):
    """The encoder dropped/delayed output. A fresh chain may recover."""


class Encoder(Protocol[T]):
    def video(self, frames: AsyncIterator[tuple[FrameRef, T]], *,
              feedback: Callable[[], Feedback] | None = None,
              status: Callable[[VideoStatus], None] | None = None) -> AsyncIterator[Video]: ...
    def audio(self, scope: Scope, samples: AsyncIterator[tuple[int, bytes]]) -> AsyncIterator[Audio]: ...
