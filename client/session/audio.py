"""Opus send loop. One source timeline survives capture retries and microphone changes."""
import asyncio
from contextlib import aclosing
from dataclasses import replace

from ..capture import BLOCK_BYTES
from ..media.streams import managed_stream


class AudioSender:
    def __init__(self, grant, desktop, *, clock, lock, age_ms, start_timeout, stall_timeout,
                 meter=False):
        self.grant, self.desktop = grant, desktop
        self.clock, self._lock = clock, lock
        self._age = age_ms * 1_000_000
        self._startup, self._stall = start_timeout, stall_timeout
        self._meter_enabled = meter
        self._level = None
        self.period, self._floor = 0, -1
        self.seq, self._timestamp = 0, None
        self.expired = self._sent = self.healthy = 0

    def advance(self, stamp):
        with self._lock:
            self.period += 1
            self._floor = stamp
            return self.period

    async def _meter(self, samples, current):
        # A mute or revoke can arrive while the encoder opens, before capture.
        if not current():
            return
        next_update = -1
        self._level = None
        async for stamp, block in samples:
            self._level = None
            if self._meter_enabled and stamp >= next_update and len(block) == BLOCK_BYTES:
                peak = max(map(abs, memoryview(block).cast("h")))
                self._level = round(100 * peak / 32768)
                next_update = stamp + 100_000_000
            yield stamp, block

    async def send(self, link, deliver, current, ready, on_live):
        self.healthy = 0
        offset = last_period = None
        faults = 0
        if not current():
            return
        if ready is not None:
            await asyncio.wait_for(ready.wait(), self._startup)
        if not current():
            return
        async with asyncio.timeout(self._startup) as watchdog, managed_stream(
                self.desktop.capture.samples(self.grant)) as samples:
            async with aclosing(self._meter(samples, current)) as metered, managed_stream(
                    self.desktop.encoder.audio(self.grant.scope, metered)) as stream:
                async for packet in stream:
                    if not current():
                        break
                    if packet.scope != self.grant.scope or packet.duration_ns <= 0:
                        raise ValueError("invalid captured audio")
                    with self._lock:
                        period = self.period
                        if packet.captured_ns < self._floor:
                            continue
                    if offset is None:
                        offset = 0
                        if self._timestamp is not None:
                            slots = round((packet.captured_ns - self._timestamp) / packet.duration_ns)
                            offset = self.seq + max(1, slots) - packet.seq
                    seq = packet.seq + offset
                    if period != last_period:
                        last_period, faults = period, 0
                    if packet.discontinuity:
                        faults |= packet.discontinuity
                    if self.clock() - packet.captured_ns > self._age:
                        self.expired += 1
                        continue
                    self._sent += 1
                    packet = replace(packet, seq=seq, epoch=period, discontinuity=faults,
                                     sent_index=self._sent)
                    faults = 0
                    # Do not reuse an uncertain sequence number after a transport error.
                    self._timestamp, self.seq = packet.captured_ns, packet.seq
                    delivered = await deliver(link, "audio", packet)
                    if delivered is False:
                        return
                    if delivered is None:
                        faults |= packet.discontinuity | 1
                        continue
                    watchdog.reschedule(asyncio.get_running_loop().time() + self._stall)
                    self.healthy += 1
                    if current() and period == self.period:
                        on_live(self._level)
