"""Bounded receiver for the negotiated H.264 RTP profile.

The SRTP session authenticates packets first. Keep only one sample's fragments
per bucket. The marker identifies the final sequence number, never the first.
"""

from dataclasses import dataclass
from struct import Struct

_HEADER = Struct("!BBHII")
_START = b"\x00\x00\x00\x01"


@dataclass(frozen=True, slots=True)
class Fragment:
    ssrc: int
    timestamp: int
    sequence: int
    marker: bool
    data: bytes


def read_rtp(packet: bytes, payload_type: int) -> Fragment:
    if len(packet) <= _HEADER.size:
        raise ValueError("truncated RTP header")
    flags, tag, seq, timestamp, ssrc = _HEADER.unpack_from(packet)
    if flags >> 6 != 2 or (tag & 127) != payload_type:
        raise ValueError("unexpected RTP payload")
    start = _HEADER.size + (flags & 15) * 4
    if flags & 16:
        if start + 4 > len(packet):
            raise ValueError("truncated RTP extension")
        start += 4 + 4 * int.from_bytes(packet[start+2:start+4], "big")
    end = len(packet)
    if flags & 32:
        if not packet[-1]:
            raise ValueError("invalid RTP padding")
        end -= packet[-1]
    if start >= end:
        raise ValueError("empty RTP payload")
    return Fragment(ssrc, timestamp, seq, bool(tag & 128), packet[start:end])


class Fragments:
    def __init__(self):
        self.parts = {}
        self.marker = self.latest = None
        self.bytes = 0
        self.reordered = False
        self.invalid = False

    def add(self, part: Fragment):
        seq = part.sequence
        if self.invalid:
            return
        if seq in self.parts:
            if self.parts[seq] != part.data or part.marker != (seq == self.marker):
                self.invalid = True
            return
        if len(self.parts) >= 16384 or self.bytes + len(part.data) > 12 * 1024 * 1024:
            self.invalid = True
            return
        if part.marker:
            if self.marker is not None:
                self.invalid = True
                return
            self.marker = seq
        if self.latest is not None and (seq - self.latest) & 0xffff > 32767:
            self.reordered = True
        self.latest = seq
        self.parts[seq] = part.data
        self.bytes += len(part.data)

    def assemble(self, previous_marker):
        if self.marker is None or self.invalid:
            return None
        start = (self.marker + 1 - len(self.parts)) & 0xffff
        if previous_marker is not None and start != (previous_marker + 1) & 0xffff:
            return None
        # No decode or partial output before all fragment indices are present.
        units = []
        fragment = None
        for offset in range(len(self.parts)):
            payload = self.parts.get((start + offset) & 0xffff)
            if not payload or payload[0] & 128:
                return None
            kind = payload[0] & 31
            if kind == 28:  # FU-A
                if len(payload) < 3 or payload[1] & 32 or not 1 <= payload[1] & 31 <= 23:
                    return None
                first, final = payload[1] & 128, payload[1] & 64
                header = (payload[0] & 224) | (payload[1] & 31)
                if first:
                    if fragment is not None or final:
                        return None
                    fragment = header
                    units.extend((_START, bytes([header])))
                if fragment != header:
                    return None
                units.append(payload[2:])
                if final:
                    fragment = None
            elif fragment is not None:
                return None
            elif 1 <= kind <= 23:
                units.extend((_START, payload))
            elif kind == 24 and len(payload) > 1:  # STAP-A
                pos = 1
                while pos + 2 < len(payload):
                    size = int.from_bytes(payload[pos:pos + 2], "big")
                    pos += 2
                    if (not size or pos + size > len(payload)
                            or not 1 <= payload[pos] & 31 <= 23):
                        return None
                    units.extend((_START, payload[pos:pos + size]))
                    pos += size
                if pos != len(payload):
                    return None
            else:
                return None
        return b"".join(units) if fragment is None else None
