"""Server-side streaming speech recognition. Revisions replace a draft, never append it twice."""

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from shared.events import Audio, Scope


@dataclass(frozen=True, slots=True)
class Transcript:
    scope: Scope
    utterance_id: str
    revision: int
    kind: Literal["draft", "final", "correction", "retract"]
    text: str


SpeechStatus = Callable[[Literal["ready", "listening", "incomplete"]], None]


class Recognizer(Protocol):
    def recognize(self, audio: AsyncIterator[Audio], *,
                  status: SpeechStatus | None = None) -> AsyncIterator[Transcript]: ...
