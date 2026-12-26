"""One policy for interactive and evaluated tasks, using only public inference types."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import Protocol, runtime_checkable

from inference.api import Capabilities, Content, Finished, Generation, InferenceSession, ToolFragment, Update
from shared.events import Action, Control, Grant, Overlay

from ..actions import Dispatcher
from ..actions.channels import Channels
from ..memory import Memory
from ..observation import Observation
from ..observation.live import Schedule
from ..speech.receipts import SpeechReceipts


@runtime_checkable
class Harness(Protocol):
    grant: Grant
    cap: Capabilities
    memory: Memory
    commands: Channels
    media: dict[str, str]
    generation: int
    paused: bool
    revoked: bool
    on_observed: Callable[[int], None] | None
    speech_receipts: SpeechReceipts | None

    @property
    def actions(self) -> Dispatcher: ...
    def configure_observations(self, schedule: Schedule) -> None: ...
    def ingest(self, item: Observation) -> None: ...
    def disconnect(self) -> None: ...
    def video_status(self, error: str | None, *, through_seq: int = -1) -> None: ...
    async def control(self, event: Control) -> None: ...
    def deliverable(self, generation: int, command: Action | Overlay) -> bool: ...

    def offer(self, turn: Generation, observation: Observation) -> Update:
        """Retain source, geometry and unsent speech until the disposition is known."""
        ...

    def run(
        self, session: InferenceSession | None = None, observations: AsyncIterator[Observation] | None = None,
    ) -> AsyncGenerator[Content | ToolFragment | Finished, None]:
        """Consume turn.events(). Resolve each intent against its admitted view before dispatch.

        Finished settles one turn, never the whole session. Its IDs are not new actions.
        """
        ...
