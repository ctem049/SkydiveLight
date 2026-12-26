"""The subset of the libdatachannel 0.25 C ABI used by the desktop profile."""

from __future__ import annotations

import ctypes as c
import itertools
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from shared.protocol.failures import MediaBackpressure

I, B, S, P = c.c_int, c.c_bool, c.c_char_p, c.c_void_p
U8, U16, U32 = c.c_uint8, c.c_uint16, c.c_uint32


@dataclass(frozen=True, slots=True)
class RtcConfig:
    library: str | os.PathLike
    bind_address: str | None = None
    ice_servers: tuple[str, ...] = field(default=(), repr=False)
    relay_only: bool = False
    timeout: float = 12.0
    media_ttl: float = 0.35
    reorder_video: bool = True
    port_range: tuple[int, int] = (0, 0)
    media_reports: bool = False

    def __post_init__(self):
        lo, hi = self.port_range
        if not (0 <= lo <= hi <= 65535) or (lo == 0) != (hi == 0):
            raise ValueError("invalid ICE port range")
        if self.timeout <= 0 or not 0 < self.media_ttl <= 5:
            raise ValueError("invalid timeout")
        if self.relay_only and not self.ice_servers:
            raise ValueError("relay-only ICE requires TURN")


class _Config(c.Structure):
    _fields_ = [
        ("servers", c.POINTER(S)), ("count", I), ("proxy", S), ("bind", S),
        ("certificate_type", I), ("cert", S), ("key", S), ("passphrase", S),
        ("policy", I), ("tcp", B), ("mux", B), ("manual", B), ("force_media", B),
        ("low", U16), ("high", U16), ("mtu", I), ("message_limit", I),
        ("disable_fingerprint_verification", B),
    ]


class _Track(c.Structure):
    _fields_ = [
        ("direction", I), ("codec", I), ("payload", I), ("ssrc", U32),
        ("mid", S), ("name", S), ("msid", S), ("track_id", S), ("profile", S),
    ]


class _Reliability(c.Structure):
    _fields_ = [("unordered", B), ("unreliable", B), ("lifetime", U32), ("retries", U32)]


class _Channel(c.Structure):
    _fields_ = [
        ("reliability", _Reliability), ("protocol", S), ("negotiated", B),
        ("manual_stream", B), ("stream", U16),
    ]


class _Packetizer(c.Structure):
    _fields_ = [
        ("ssrc", U32), ("cname", S), ("payload", U8), ("rate", U32),
        ("sequence", U16), ("timestamp", U32), ("fragment", U16),
        ("separator", I), ("obu", I), ("delay_id", U8), ("delay_min", U16),
        ("delay_max", U16), ("colors", U8 * 7),
    ]


class _Frame(c.Structure):
    _fields_ = [("timestamp", U32), ("payload", U8), ("seconds", c.c_double)]


_LIMIT = 1 << 20
_TRACKS = {"video": (0, 102, 90_000), "audio": (128, 111, 48_000)}
FMTP = {"video": "packetization-mode=1", "audio": "stereo=0;sprop-stereo=0"}
# C callbacks outlive individual Python peer objects. The cookie is never reused.
_ids = itertools.count(1)
_owners = {}


def _post(cookie, *args):
    owner = _owners.get(cookie)
    if owner is not None:
        owner(*args)


@c.CFUNCTYPE(None, I, I, P)
def _gathered(peer, value, cookie):
    if value == 2:
        _post(cookie, "gathered")


@c.CFUNCTYPE(None, I, I, P)
def _state(peer, value, cookie):
    if value >= 3:
        _post(cookie, "closed", value)


@c.CFUNCTYPE(None, I, I, P)
def _track(peer, track, cookie):
    _post(cookie, "track", track)


@c.CFUNCTYPE(None, I, P)
def _open(channel, cookie):
    _post(cookie, "open", channel)


@c.CFUNCTYPE(None, I, P)
def _closed(channel, cookie):
    _post(cookie, "closed", channel)


@c.CFUNCTYPE(None, I, P, I, P)
def _message(channel, data, size, cookie):
    if not 0 < size <= _LIMIT:
        _post(cookie, "invalid")
        return
    _post(cookie, "message", channel, c.string_at(data, size))


@c.CFUNCTYPE(None, I, P, I, P)
def _rtp(track, data, size, cookie):
    if not 0 < size <= 65535:
        _post(cookie, "invalid")
        return
    _post(cookie, "rtp", track, c.string_at(data, size))


@c.CFUNCTYPE(None, I, P, I, c.POINTER(_Frame), P)
def _frame(track, data, size, info, cookie):
    if not info or not 0 < size <= 12 * 1024 * 1024:
        _post(cookie, "invalid")
        return
    header = info.contents
    _post(cookie, "frame", track, header.payload, header.timestamp, c.string_at(data, size))


def _check(v):
    if v < 0:
        raise ConnectionError(f"RTC operation failed ({v})")
    return v


def check_library(path):
    """Resolve the actual media ABI without allocating a peer or binding a port."""
    lib = c.CDLL(str(Path(path).resolve(strict=True)))
    required = """
        rtcAddTrackEx rtcChainRtcpNackResponder rtcChainRtcpReceivingSession
        rtcChainRtcpSrReporter rtcCreateDataChannelEx rtcCreatePeerConnection rtcDelete
        rtcDeletePeerConnection rtcGetBufferedAmount rtcGetLocalDescription
        rtcGetSelectedCandidatePair rtcGetTrackMid rtcIsOpen rtcSendMessage
        rtcSetClosedCallback rtcSetFrameCallback rtcSetGatheringStateChangeCallback
        rtcSetH264Depacketizer rtcSetH264Packetizer rtcSetLocalDescription
        rtcSetMessageCallback rtcSetOpenCallback rtcSetOpusDepacketizer rtcSetOpusPacketizer
        rtcSetRemoteDescription rtcSetStateChangeCallback rtcSetTrackCallback
        rtcSetTrackRtpTimestamp rtcSetUserPointer
    """.split()
    if any(not hasattr(lib, name) for name in required):
        raise RuntimeError("RTC media ABI incomplete")
    return len(required)


class Native:
    def __init__(self, config: RtcConfig, notify):
        self.lib = lib = c.CDLL(str(Path(config.library).resolve(strict=True)))
        lib.rtcSetUserPointer.restype = None
        lib.rtcIsOpen.restype = B
        self.reorder = config.reorder_video
        self.cookie = P(next(_ids))
        self.channels = {}
        self.tracks = {}
        self.objects = set()
        servers = (S * len(config.ice_servers))(*(s.encode() for s in config.ice_servers))
        cfg = _Config(servers=servers, count=len(servers),
                      bind=config.bind_address.encode() if config.bind_address else None,
                      policy=int(config.relay_only), manual=True, force_media=True,
                      low=config.port_range[0], high=config.port_range[1], message_limit=_LIMIT)
        self.pc = _check(lib.rtcCreatePeerConnection(c.byref(cfg)))
        _owners[self.cookie.value] = notify
        try:
            lib.rtcSetUserPointer(self.pc, self.cookie)
            _check(lib.rtcSetGatheringStateChangeCallback(self.pc, _gathered))
            _check(lib.rtcSetStateChangeCallback(self.pc, _state))
            _check(lib.rtcSetTrackCallback(self.pc, _track))
            for i, name in enumerate(("display", "metadata")):
                init = _Channel(negotiated=True, manual_stream=True, stream=i)
                channel = _check(lib.rtcCreateDataChannelEx(self.pc, name.encode(), c.byref(init)))
                self.channels[name] = channel
                self._register(channel)
                _check(lib.rtcSetMessageCallback(channel, _message))
        except BaseException:
            self.close()
            raise

    def _register(self, obj):
        self.objects.add(obj)
        self.lib.rtcSetUserPointer(obj, self.cookie)
        _check(self.lib.rtcSetOpenCallback(obj, _open))
        _check(self.lib.rtcSetClosedCallback(obj, _closed))

    def sender(self, kind):
        codec, payload, rate = _TRACKS[kind]
        ssrc = secrets.randbelow(0xffffffff) + 1
        init = _Track(1, codec, payload, ssrc, kind.encode(), b"desktop", b"media", kind.encode(),
                      FMTP[kind].encode())
        track = _check(self.lib.rtcAddTrackEx(self.pc, c.byref(init)))
        self._register(track)
        self.tracks[kind] = track
        fmt = _Packetizer(ssrc, b"desktop", payload, rate, secrets.randbits(16), 0, 1100, 3)
        setup = self.lib.rtcSetH264Packetizer if kind == "video" else self.lib.rtcSetOpusPacketizer
        _check(setup(track, c.byref(fmt)))
        _check(self.lib.rtcChainRtcpSrReporter(track))
        _check(self.lib.rtcChainRtcpNackResponder(track, 512))

    def receiver(self, track, allowed):
        self._register(track)
        mid = c.create_string_buffer(32)
        _check(self.lib.rtcGetTrackMid(track, mid, len(mid)))
        kind = mid.value.decode("ascii")
        if kind not in allowed or kind in self.tracks:
            raise PermissionError("unexpected inbound RTC track")
        self.tracks[kind] = track
        if kind == "video" and self.reorder:
            _check(self.lib.rtcChainRtcpReceivingSession(track))
            _check(self.lib.rtcSetMessageCallback(track, _rtp))
            return
        if kind == "video":
            _check(self.lib.rtcSetH264Depacketizer(track, 1))
        else:
            _check(self.lib.rtcSetOpusDepacketizer(track))
        _check(self.lib.rtcChainRtcpReceivingSession(track))
        _check(self.lib.rtcSetFrameCallback(track, _frame))

    def set_local(self, kind):
        _check(self.lib.rtcSetLocalDescription(self.pc, kind.encode()))

    def description(self):
        buf = c.create_string_buffer(65536)
        _check(self.lib.rtcGetLocalDescription(self.pc, buf, len(buf)))
        return buf.value

    def set_remote(self, kind, sdp):
        _check(self.lib.rtcSetRemoteDescription(self.pc, sdp, kind.encode()))

    def open(self):
        return all(self.lib.rtcIsOpen(obj) for obj in self.objects)

    def selected_pair(self):
        local, remote = c.create_string_buffer(1024), c.create_string_buffer(1024)
        _check(self.lib.rtcGetSelectedCandidatePair(
            self.pc, local, len(local), remote, len(remote)))
        return local.value.decode(), remote.value.decode()

    def send(self, name, data):
        channel = self.channels[name]
        if len(data) > _LIMIT:
            raise BufferError(f"RTC {name} capacity exceeded")
        if _check(self.lib.rtcGetBufferedAmount(channel)) > 512 * 1024:
            if name == "metadata":
                raise MediaBackpressure("metadata queue full before submission")
            raise BufferError(f"RTC {name} capacity exceeded")
        _check(self.lib.rtcSendMessage(channel, data, len(data)))

    def media_backlog(self):
        # SCTP metadata is reliable. libdatachannel's RTP tracks do not
        # expose a meaningful UDP queue length via rtcGetBufferedAmount.
        return _check(self.lib.rtcGetBufferedAmount(self.channels["metadata"]))

    def send_media(self, kind, timestamp, data):
        track = self.tracks[kind]
        _check(self.lib.rtcSetTrackRtpTimestamp(track, U32(timestamp)))
        _check(self.lib.rtcSendMessage(track, data, len(data)))

    def close(self):
        if self.pc is None:
            return
        _owners.pop(self.cookie.value, None)
        for obj in self.objects:
            self.lib.rtcDelete(obj)
        self.lib.rtcDeletePeerConnection(self.pc)
        self.pc = None
