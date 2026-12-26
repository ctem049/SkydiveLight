"""The capture/encoder contract allows any AsyncIterator, including async generators."""
from contextlib import asynccontextmanager

from ..diagnostics import cleanup_step


@asynccontextmanager
async def managed_stream(stream):
    primary = None
    try:
        yield stream
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            with cleanup_step(primary, "media stream close"):
                await close()
