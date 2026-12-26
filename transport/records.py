"""Length-delimited records on one mutually authenticated connection."""
import asyncio
from contextlib import suppress
from struct import Struct

_LENGTH = Struct("!I")
CONTROL_LIMIT = 2 ** 20
SIGNAL_LIMIT = 65536


def frame(data, limit=SIGNAL_LIMIT):
    if not 0 < len(data) <= limit:
        raise ValueError("invalid control record size")
    return _LENGTH.pack(len(data)) + data


async def send(writer, *records, limit=SIGNAL_LIMIT):
    for data in records:
        writer.write(frame(data, limit))
    await writer.drain()


async def read(reader, *, limit=SIGNAL_LIMIT):
    size, = _LENGTH.unpack(await reader.readexactly(_LENGTH.size))
    if not 0 < size <= limit:
        raise ValueError("invalid control record size")
    return await reader.readexactly(size)


async def finish(writer):
    writer.close()
    with suppress(OSError, TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), 1)
