"""One authorization binds one runtime. Concrete resources come from deployment."""

from typing import Protocol

from shared.events import Grant
from shared.protocol import ServerLink

from ..harness import Harness
from ..observation import Observer
from ..speech import Recognizer


class Runtime(Protocol):
    async def serve(
        self, grant: Grant, link: ServerLink, *, harness: Harness,
        observer: Observer, speech: Recognizer,
    ) -> None:
        """Run input, inference and dispatch concurrently. On loss of grant stop all three."""
        ...
