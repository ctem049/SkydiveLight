"""Pin preflight ownership to one route. Transport construction stays with the caller."""
import asyncio


class SelectedConnection:
    """One control connection at a time. A grant can never consume another route's preflight."""

    def __init__(self, open_channel):
        self._open = open_channel
        self._channel = self._route = None
        self._transition = asyncio.Lock()
        self._checked = self._connecting = False
        self._probe = None

    @property
    def active(self):
        return self._channel is not None or self._transition.locked()

    def models(self, route):
        # A model can be offline even though the authenticated directory was received.
        if route == self._route and not self._transition.locked():
            models = getattr(self._channel, "models", ())
            if isinstance(models, tuple):
                return models
        return ()

    def identity(self, route):
        channel = self._channel
        if (self._checked and not self._transition.locked() and route == self._route
                and channel is not None and channel.inspected_peer):
            return channel.host, channel.port, channel.name, channel.inspected_peer
        return None

    async def inspect(self, route, *, warm):
        # Probes can supersede other probes, never a submitted grant.
        if self._connecting:
            raise PermissionError("connection in progress")
        async with self._transition:
            self._checked = False
            await self._retire(disconnect=route != self._route)
            if self._channel is None or self._route != route:
                self._channel = self._open(route)
                self._route = route
            probe = self._probe = asyncio.create_task(self._channel.inspect(warm=warm))
        try:
            result = await asyncio.shield(probe)
            if probe is not self._probe or self._transition.locked():
                raise asyncio.CancelledError
            self._checked = True
            return result
        finally:
            if self._probe is probe:
                if probe.done():
                    self._probe = None
                elif not probe.cancelling():
                    # The next selection (or close) must still join this task.
                    probe.cancel()

    async def connect(self, route, offer):
        if (not self._checked or route != self._route or self._transition.locked()):
            raise PermissionError("no current preflight for this deployment")
        # Only the bounded handshake needs exclusive access. The peer owns its live connection.
        async with self._transition:
            if not self._checked or route != self._route:
                raise PermissionError("preflight changed")
            self._connecting = True
            try:
                return await self._channel.connect(offer)
            except BaseException:
                self._checked = False
                raise
            finally:
                self._connecting = False

    async def _retire(self, *, disconnect):
        if self._probe is None and not (disconnect and self._channel):
            return
        # A second switch may cancel the caller while it drains the first.
        # Keep the lock until the writer is returned or closed.
        cleanup = asyncio.create_task(self._drain(disconnect))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def _drain(self, disconnect):
        probe, self._probe = self._probe, None
        if probe is not None:
            if not probe.cancelling():
                probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        if disconnect and self._channel is not None:
            channel, self._channel = self._channel, None
            self._route = None
            await channel.close()

    async def close(self):
        async with self._transition:
            self._checked = False
            await self._retire(disconnect=True)
