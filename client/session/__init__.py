"""Client lifecycle. Device stop must not wait on a socket, model or event loop."""

from typing import Protocol

from shared.events import Grant
from shared.protocol import ClientLink


class DesktopSession(Protocol):
    async def connect(self, grant: Grant) -> ClientLink:
        """Open authenticated outbound channels only for this local authorization."""
        ...

    async def run(self, grant: Grant, link: ClientLink) -> None:
        """Pump media, commands and receipts independently. Disconnect revokes execution."""
        ...

    def pause_input(self) -> None: ...
    def revoke(self) -> None: ...
