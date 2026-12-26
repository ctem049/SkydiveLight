"""Server selects frames and retains their geometry until dependent output is resolved."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from inference.api import RGB
from shared.events import FrameRef, Video

from ..speech import Transcript

if TYPE_CHECKING:
    from .display import Display


@dataclass(frozen=True, slots=True)
class Region:
    """Half-open rectangle in the coordinate space specified by the owning field."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class View:
    source: FrameRef
    image: RGB
    region: Region  # source pixels before resize
    content: Region  # active rectangle in the model canvas, excluding padding
    display: "Display | None" = None
    source_change_seq: int | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class Observation:
    """Text alone preserves the last accepted frame. Do not resubmit an accepted transcript."""

    view: View | None
    speech: tuple[Transcript, ...]
    feedback: str
    deadline_ns: int | None = None
    speech_prompt: str | None = None
    confirmed_edit: bool = False  # physical resume confirmed the last paused final


class Observer(Protocol):
    async def ingest(self, frame: Video) -> None: ...
    def select(self, *, after_seq: int | None) -> View | None:
        """Select the latest eligible frame at submission time. Zoom affects one view."""
        ...
    def to_source(self, view: View, x: int, y: int) -> tuple[int, int]:
        """Reject padding or stale geometry. Never substitute the current display."""
        ...
