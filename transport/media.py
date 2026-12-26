"""Join complete RTP samples to the original capture before decoding.

The mapping is per authenticated connection and per negotiated MID. RTP timestamps
wrap, so the reliable side carries the full media clock and a send ordinal. A
missing mapping or an incomplete access unit must never advance a decoder.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
import re
from struct import Struct

from shared.events import Audio, Video
from shared.wire import decode, encode

from .rtp import Fragments

_HEADER = Struct("!QQ32s")
_START = re.compile(b"\x00\x00\x00?\x01")
_LONG = b"\x00\x00\x00\x01"
_MASK = 2**32 - 1
_LIMIT = 12 * 1024 * 1024


def _signature(kind, data):
    if not data or len(data) > _LIMIT:
        raise ValueError("invalid media length")
    if kind == "audio":
        return sha256(data).digest(), True
    # Transport reconstitutes four-byte Annex B separators. Normalize only
    # those separators; verify every NAL, including parameter sets and SEI.
    if not data.startswith((_LONG, _LONG[1:])):
        raise ValueError("expected Annex B")
    digest = sha256()
    types = set()
    previous = 0
    for match in _START.finditer(data):
        if previous:
            if match.start() == previous:
                raise ValueError("empty NAL")
            digest.update(memoryview(data)[previous:match.start()])
        previous = match.end()
        if previous == len(data):
            raise ValueError("empty final NAL")
        types.add(data[previous] & 31)
        digest.update(_LONG)
    digest.update(memoryview(data)[previous:])
    return digest.digest(), {5, 7, 8} <= types


def _source(packet):
    return packet.frame if isinstance(packet, Video) else packet


def _ticks(packet):
    rate = 90_000 if isinstance(packet, Video) else 48_000
    return _source(packet).captured_ns * rate // 1_000_000_000


class Sender:
    def __init__(self, kind):
        self.kind = kind
        self.serial = 0
        self.last_tick = self.last_seq = -1

    def describe(self, packet):
        tick = _ticks(packet)
        seq = _source(packet).seq
        if tick <= self.last_tick or seq <= self.last_seq:
            raise ValueError("nonmonotonic capture identity")
        digest, _ = _signature(self.kind, packet.data)
        metadata = encode(replace(packet, data=b""))
        self.serial += 1
        self.last_tick, self.last_seq = tick, seq
        return tick & _MASK, _HEADER.pack(self.serial, tick, digest) + metadata


def metadata(message):
    if len(message) <= _HEADER.size:
        raise ValueError("truncated media metadata")
    ordinal, tick, digest = _HEADER.unpack_from(message)
    packet = decode(message[_HEADER.size:])
    if (not isinstance(packet, (Video, Audio)) or packet.data or not ordinal
            or tick != _ticks(packet)):
        raise ValueError("invalid media metadata")
    return packet, ordinal, tick, digest


@dataclass(slots=True)
class _Sample:
    created: float
    descriptor: tuple | None = None
    payload: bytes | None = None
    fragments: Fragments | None = None


class Join:
    """Bound reordered arrivals by age, count and bytes. Skip unresolved samples."""

    def __init__(self, kind, ttl, *, capacity=64, byte_limit=24 * 1024 * 1024):
        self.kind, self.ttl = kind, ttl
        self.capacity, self.limit = capacity, byte_limit
        self.pending = OrderedDict()
        self.bytes = self.serial = 0
        self.losses = Counter()
        self.marker = None
        self.repaired = 0
        self.last_tick = self.last_seq = -1
        self.needs_idr = True
        self.independent = False

    @property
    def dropped(self):
        return sum(self.losses.values())

    def _remove(self, key):
        sample = self.pending.pop(key)
        self.bytes -= sample.fragments.bytes if sample.fragments else len(sample.payload or b"")
        return sample

    def expire(self, now):
        while self.pending:
            key = next(iter(self.pending))
            if (now - self.pending[key].created < self.ttl and len(self.pending) <= self.capacity
                    and self.bytes <= self.limit):
                break
            sample = self._remove(key)
            if sample.descriptor is None:
                self.losses["missing_mapping"] += 1
            else:
                self.losses["incomplete" if sample.fragments else "missing_media"] += 1

    def feed(self, timestamp, now, *, descriptor=None, data=None, fragment=None):
        self.expire(now)
        if descriptor:
            packet, ordinal, tick, digest = descriptor
            if (tick & _MASK != timestamp or ordinal <= self.serial or tick <= self.last_tick
                    or _source(packet).seq <= self.last_seq):
                self.losses["stale_mapping"] += 1
                return None
        entry = self.pending.setdefault(timestamp, _Sample(now))
        if descriptor:
            if entry.descriptor and entry.descriptor != descriptor:
                raise ValueError("conflicting media identities")
            entry.descriptor = descriptor
        elif fragment is not None:
            if entry.fragments is None:
                entry.fragments = Fragments()
            previous = entry.fragments.bytes
            entry.fragments.add(fragment)
            self.bytes += entry.fragments.bytes - previous
        elif entry.payload is None:
            entry.payload = data
            self.bytes += len(data)
        elif data != entry.payload:
            self._remove(timestamp)
            self.losses["conflicting_media"] += 1
            return None

        self.expire(now)
        if timestamp not in self.pending or not entry.descriptor:
            return None
        packet, ordinal, tick, digest = entry.descriptor
        if entry.fragments:
            # A marker may arrive before earlier fragments. A non-matching
            # suffix is only a candidate, never a reason to advance the stream.
            previous = self.marker if ordinal == self.serial + 1 else None
            payload = entry.fragments.assemble(previous)
            if not payload or sha256(payload).digest() != digest:
                return None
            entry.payload = payload
        if entry.payload is None:
            return None
        self._remove(timestamp)
        seq = _source(packet).seq
        if ordinal <= self.serial or tick <= self.last_tick or seq <= self.last_seq:
            self.losses["late_match"] += 1
            return None
        if entry.fragments:
            self.marker = entry.fragments.marker
        if ordinal != self.serial + 1:
            self.needs_idr = True
        self.last_tick, self.last_seq, self.serial = tick, seq, ordinal
        try:
            actual, independent = _signature(self.kind, entry.payload)
        except ValueError:
            actual, independent = None, False
        if actual != digest or (self.needs_idr and not independent):
            self.needs_idr = True
            self.losses["integrity" if actual != digest else "waiting_for_idr"] += 1
            return None
        if entry.fragments and entry.fragments.reordered:
            self.repaired += 1
        self.needs_idr = False
        self.independent = independent
        return replace(packet, data=entry.payload)
