"""Connect explicitly chosen inference processes and own their handles for one grant."""
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace

from inference.api import RGB
from inference.ipc import Grid, Target, connect
from server.actions.protocol import ActionProtocol
from server.codex.transport import CLI
from shared.events import Grant, Video

from .live import Endpoint, Settings, build
from .profiles import check_limits, check_pair, check_roles


@asynccontextmanager
async def open_live(grant: Grant, settings: Settings, endpoint: Endpoint, *,
                    foreground: Target, background: Target | None,
                    decode: Callable[[Video], Awaitable[RGB]], cli: CLI,
                    protocol: ActionProtocol | None = None, slot_count: int = 8, connector=connect):
    """Only probe enabled roles. Never redirect to an unselected instance or rank."""
    if foreground.model != settings.model.value:
        raise ValueError("unexpected foreground model")
    if type(slot_count) is not int or not 0 <= slot_count <= 8:
        raise ValueError("invalid frame slot count")
    grid = Grid(*endpoint.display.grid, slot_count) if grant.video and slot_count else None
    foreground = replace(foreground, grid=grid)
    if background is not None:
        background = replace(background, grid=grid)
    async with AsyncExitStack() as resources:
        front = await resources.enter_async_context(connector(foreground))
        check_limits(front, settings, cli)
        back = None
        if background is not None and settings.memory is not None:
            check_roles(foreground, background)
            if foreground == background:
                back = front  # Same selected rank, separate sessions and salts.
            else:
                back = await resources.enter_async_context(connector(background))
                check_limits(back, settings, cli)
            check_pair(foreground, background, front, back)
        yield build(grant, settings, endpoint, foreground=front, background=back,
                    decode=decode, cli=cli, protocol=protocol)
