"""The authorization owns the audio stream. Recognition attempts only borrow it."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from shared.events import Audio, Scope
from ..speech import Recognizer, Transcript


class AudioReader:
    """Keep at most one unresolved read across a recognizer reconnect."""

    def __init__(self, source: AsyncIterator[Audio], scope: Scope):
        self.source = source
        self.scope = scope
        self.last = -1
        self.pending = None

    def __aiter__(self):
        return self

    async def __anext__(self) -> Audio:
        while True:
            if self.pending is None:
                self.pending = asyncio.ensure_future(anext(self.source))
            # If a worker loses its socket it cancels the iterator it borrowed.
            # The next worker inherits the still outstanding read, even if ready.
            chunk = await asyncio.shield(self.pending)
            self.pending = None
            if chunk.scope == self.scope and type(chunk.seq) is int and chunk.seq > self.last:
                self.last = chunk.seq
                return chunk

    async def aclose(self):
        if self.pending is not None:
            self.pending.cancel()
            await asyncio.gather(self.pending, return_exceptions=True)
            self.pending = None
        close = getattr(self.source, "aclose", None)
        if close is not None:
            await close()


_BLOCK_NS = 20_000_000
_SILENCE = bytes(640)


@dataclass(frozen=True, slots=True)
class DecodedPCM:
    """16 kHz mono s16le. Sequence numbers refer to the source's 20 ms slots."""
    recognizer: Recognizer
    repair_packets: int = 2

    @property
    def final_timeout(self):
        return getattr(getattr(self.recognizer, "settings", None), "final_timeout", 5.)

    def __post_init__(self):
        if type(self.repair_packets) is not int or self.repair_packets < 0:
            raise ValueError("invalid audio repair window")

    async def packets(self, source: AsyncIterator[Audio]) -> AsyncIterator[Audio]:
        previous = None
        async for chunk in source:
            if (chunk.duration_ns != _BLOCK_NS or len(chunk.data) != len(_SILENCE)
                    or type(chunk.seq) is not int or chunk.seq < 0):
                raise ValueError("expected one 20 ms PCM16 packet")
            if previous is not None:
                if previous.scope != chunk.scope or previous.epoch != chunk.epoch:
                    raise ValueError("audio grant changed")
                missing = chunk.seq - previous.seq - 1
                if missing < 0:
                    continue
                # Preserve larger gaps for the recognizer's speech-aware loss policy.
                if 0 < missing <= self.repair_packets:
                    for n in range(1, missing + 1):
                        yield Audio(chunk.scope, previous.seq + n,
                                    previous.captured_ns + n * _BLOCK_NS, _BLOCK_NS, _SILENCE, chunk.epoch)
            previous = chunk
            yield chunk

    def recognize(self, audio: AsyncIterator[Audio], *, status=None) -> AsyncIterator[Transcript]:
        kwargs = {"status": status} if status is not None else {}
        return self.recognizer.recognize(self.packets(audio), **kwargs)
