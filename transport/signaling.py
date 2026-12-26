"""Desktop signaling over an operator-provided stream or TLS."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from hashlib import sha256
from inspect import isawaitable
from secrets import token_bytes

from shared.protocol.desktop import DesktopOffer
from shared.protocol.failures import HandshakeRejected, Rejection, SetupTimeout
from shared.protocol.desktop import DesktopCatalog
from shared.protocol.preferences import valid_model_id
from shared.wire import decode, encode

from ._native import FMTP
from .link import Client, Server
from .trusted import ServerPin, TrustedServer, bind_address
from .endpoints import validate_tls as _validate_tls
from .records import SIGNAL_LIMIT, finish as _finish, read as _read, send as _send

_PROFILE = b"skydivelight-rtc/5;h264-annexb-90000;opus-mono-48000-20;control-display-map"
_PROBE = b"inspect/" + _PROFILE
_WARM = b"prepare/" + _PROFILE
_WARM_SECONDS = 60
TASK_ALPN = "skydivelight-desktop-catalog/3"
TASK_DIRECTORY_ALPN = "skydivelight-desktop-directory/3"
SINGLE_PROTOCOLS = (TASK_ALPN,)
CATALOG_PROTOCOLS = (TASK_DIRECTORY_ALPN, TASK_ALPN)
_REJECT = b"reject/1/"


async def _reply(reader):
    record = await _read(reader)
    if record.startswith(_REJECT):
        try:
            reason = Rejection(record[len(_REJECT):].decode("ascii"))
        except ValueError:
            reason = Rejection.DENIED
        raise HandshakeRejected(reason)
    return record


def _require_protocol(protocol):
    if protocol not in CATALOG_PROTOCOLS:
        raise ValueError("incompatible desktop protocol")


async def _profile(reader, header):
    if header != _PROFILE:
        raise ValueError("incompatible RTC media profile")
    offer = decode(await _read(reader))
    if not isinstance(offer, DesktopOffer):
        raise ValueError("expected a DesktopOffer")
    scope = offer.grant.scope
    if not scope.session_id or scope.epoch < 0:
        raise ValueError("invalid authorization scope")
    if any(x >= right or y >= bottom for x, y, right, bottom in offer.monitors):
        raise ValueError("invalid physical geometry")
    return offer


def _parameters(line):
    result = {}
    for part in line.split(";"):
        key, sep, value = part.partition("=")
        key = key.strip().lower()
        if not sep or not key or not value.strip() or key in result:
            raise PermissionError("invalid codec parameters")
        result[key] = value.strip()
    return result


def _sdp(data, grant, *, answer):
    if b"\x00" in data or len(data) > SIGNAL_LIMIT:
        raise ValueError("malformed SDP")
    fields = data.decode("utf-8").splitlines()
    expected = {"application": "UDP/DTLS/SCTP webrtc-datachannel"}
    if grant.video:
        expected["video"] = "UDP/TLS/RTP/SAVPF 102"
    if grant.audio:
        expected["audio"] = "UDP/TLS/RTP/SAVPF 111"
    starts = [i for i, field in enumerate(fields) if field.startswith("m=")]
    if len(starts) != len(expected) or not any(
            f.startswith("a=fingerprint:sha-256 ") for f in fields):
        raise PermissionError("missing DTLS identity or unexpected tracks")
    for start, end in zip(starts, starts[1:] + [len(fields)]):
        kind, port, profile = fields[start][2:].split(" ", 2)
        if expected.pop(kind, None) != profile or not 0 < int(port) <= 65535:
            raise PermissionError("unauthorized or inactive RTC track")
        if kind != "application":
            section = fields[start + 1:end]
            codec = "102 h264/90000" if kind == "video" else "111 opus/48000/2"
            params = [s.split(None, 1) for s in section if s.startswith("a=fmtp:")]
            if ([s for s in section if s.startswith("a=mid:")] != [f"a=mid:{kind}"]
                    or len(params) != 1 or len(params[0]) != 2
                    or params[0][0] != "a=fmtp:" + codec.split()[0]
                    or _parameters(params[0][1]) != _parameters(FMTP[kind])
                    or [s.lower()[9:] for s in section if s.startswith("a=rtpmap:")] != [codec]
                    or [s for s in section if s in {
                        "a=sendonly", "a=recvonly", "a=sendrecv", "a=inactive"
                    }] != ["a=recvonly" if answer else "a=sendonly"]):
                raise PermissionError("RTC codec or direction mismatch")
    return data


async def _ready(reader):
    if await _read(reader) != b"ready":
        raise ConnectionError("peer did not acknowledge RTC")


async def _open_media(peer, reader, advance):
    """Notice control EOF during ICE, even if the native peer never calls back."""
    remote = asyncio.create_task(_ready(reader))
    local = asyncio.create_task(peer.wait_open())
    try:
        await asyncio.wait((local, remote), return_when=asyncio.FIRST_COMPLETED)
        if remote.done():
            remote.result()
        await local
        advance("confirm")
        await remote
    finally:
        for task in (remote, local):
            if not task.done():
                task.cancel()
        await asyncio.gather(remote, local, return_exceptions=True)


_EXTERNAL = b"skydivelight-desktop/1"


class ExternalListener:
    """Admission is managed upstream. The instance ID detects restarts, not identity."""

    def __init__(self):
        self.instance = token_bytes(16)

    def __contains__(self, peer):
        return peer is self


async def _external_protocol(reader, writer):
    await _send(writer, _EXTERNAL)
    protocol = (await _read(reader, limit=64)).decode("ascii")
    instance = await _read(reader, limit=16)
    if protocol not in CATALOG_PROTOCOLS or len(instance) != 16:
        raise ValueError("incompatible desktop transport")
    return protocol, instance.hex()


class Connection:
    """A prepared stream can be consumed by exactly one subsequent grant."""

    def __init__(self, *, host, port, tls, config, server_hostname=None, pin_preflight=False, model=None,
                 external=False):
        if external:
            if tls is not None or server_hostname is not None:
                raise ValueError("external desktop transport cannot use TLS settings")
        elif not isinstance(tls, ServerPin):
            _validate_tls(tls, True)
        self.host, self.port, self.tls = host, port, tls
        self.config, self.name = config, server_hostname or host
        self.pin_preflight = pin_preflight
        self.inspected_peer = None
        self.inspected_protocol = None
        self._prepared = None
        self.model = model
        self.models = ()

    async def _open(self):
        if self.tls is None:
            reader, writer = await asyncio.open_connection(self.host, self.port)
        elif isinstance(self.tls, ServerPin):
            reader, writer = await self.tls.open(self.host, self.port, self.name, self.config.timeout)
        else:
            reader, writer = await asyncio.open_connection(
                self.host, self.port, ssl=self.tls, server_hostname=self.name,
                ssl_handshake_timeout=self.config.timeout, ssl_shutdown_timeout=1)
        try:
            if self.tls is None:
                protocol, instance = await _external_protocol(reader, writer)
            else:
                tls = writer.get_extra_info("ssl_object")
                protocol = tls.selected_alpn_protocol()
                _require_protocol(protocol)
                instance = sha256(tls.getpeercert(binary_form=True)).hexdigest() if self.pin_preflight else None
            if protocol == TASK_DIRECTORY_ALPN:
                models = tuple((await _read(reader, limit=1024)).decode("ascii").split(","))
                if (not 1 <= len(models) <= 16 or len(set(models)) != len(models)
                        or not all(map(valid_model_id, models))):
                    raise ValueError("invalid model directory")
                self.models = models
                model = self.model or models[0]
                if model not in models:
                    raise PermissionError("requested model unavailable")
                await _send(writer, model.encode("ascii"))
                self.model = model
            elif self.models:
                raise PermissionError("lost verified model directory")
            return reader, writer, protocol, instance
        except BaseException:
            await _finish(writer)
            raise

    async def close(self):
        if self._prepared:
            (_, writer, *_), self._prepared = self._prepared, None
            await _finish(writer)

    async def inspect(self, *, warm=False) -> DesktopCatalog:
        """Preflight does not exchange a grant, SDP or media."""
        self.inspected_protocol = None
        if not warm:
            await self.close()
        header = _WARM if warm else _PROBE
        async with asyncio.timeout(self.config.timeout):
            reader, writer, protocol, instance = await self._take()
            deadline = asyncio.get_running_loop().time() + _WARM_SECONDS - 5
            try:
                await _send(writer, header)
                if await _reply(reader) != header:
                    raise ConnectionError("incompatible preflight")
                result = decode(await _read(reader))
                if not isinstance(result, DesktopCatalog):
                    raise ValueError("unexpected profile")
                if self.models and result.defaults.model != self.model:
                    raise PermissionError("wrong model on selected route")
                self.inspected_peer = instance
                self.inspected_protocol = protocol
                if warm:
                    self._prepared = reader, writer, protocol, instance, deadline
                return result
            finally:
                if not self._prepared:
                    await _finish(writer)

    async def _take(self):
        if self._prepared:
            (reader, writer, protocol, instance, deadline), self._prepared = self._prepared, None
            if (asyncio.get_running_loop().time() < deadline and not reader.at_eof()
                    and not reader.exception() and not writer.is_closing()):
                return reader, writer, protocol, instance
            await _finish(writer)
        # Retry a transient TCP failure once, before any grant bytes exist.
        # TLS verification, policy errors and failures after offer are terminal.
        try:
            return await self._open()
        except (ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError):
            await asyncio.sleep(.1)
            return await self._open()

    async def connect(self, offer: DesktopOffer) -> Client:
        """Never retry once a grant has been submitted."""
        peer = writer = None
        phase = "control"

        def advance(next_phase):
            nonlocal phase
            phase = next_phase

        try:
            async with asyncio.timeout(self.config.timeout):
                reader, writer, protocol, instance = await self._take()
                if self.inspected_peer and instance != self.inspected_peer:
                    raise PermissionError("desktop instance changed after preflight")
                if self.inspected_peer and self.inspected_protocol and protocol != self.inspected_protocol:
                    raise PermissionError("desktop protocol changed after preflight")
                advance('gather')
                peer = Client(offer, self.config, client=True)
                local = await peer.local_description()
                advance("answer")
                await _send(writer, _PROFILE, encode(offer), local)
                if await _profile(reader, await _reply(reader)) != offer:
                    raise PermissionError("peer changed desktop authorization")
                peer.remote_description(_sdp(await _read(reader), offer.grant, answer=True))
                advance("media")
                await _open_media(peer, reader, advance)
                await _send(writer, b"ready")
                peer.annotation_reports = offer.grant.overlay
                peer.bind_control(reader, writer)
                advance(None)
                return peer
        except BaseException as exc:
            failed = phase
            if writer:
                await _finish(writer)
            if peer:
                await peer.close()
            if isinstance(exc, TimeoutError):
                raise SetupTimeout(failed) from exc
            raise


async def inspect_service(**options) -> DesktopCatalog:
    return await Connection(**options).inspect()


async def connect(offer: DesktopOffer, **options) -> Client:
    return await Connection(**options).connect(offer)


class Listener:
    """One fresh scoped RTC peer per accepted call."""

    def __init__(self, config, authorize, inspect, routes=None, permitted=None, *, lan=None):
        self._lan = lan
        self._routes = dict(routes or {})
        self._permitted = permitted
        self._inspect = inspect
        self._config, self._authorize = config, authorize
        self._tasks, self._peers = set(), set()
        self._active = set()
        self._epochs = {}
        self._ready = asyncio.Queue(32)
        self._closed = False
        self.rejected = 0
        self.rejection_counts = Counter()

    @property
    def port(self):
        return self._server.sockets[0].getsockname()[1]

    async def _incoming(self, reader, writer):
        if self._closed or len(self._tasks) >= 32:
            await _finish(writer)
            return
        task = asyncio.current_task()
        self._tasks.add(task)
        peer = None
        active_id = None
        can_reply, authorized = False, False
        stage = Rejection.DENIED
        try:
            async with asyncio.timeout(self._config.timeout) as timeout:
                if isinstance(self._permitted, ExternalListener):
                    if await _read(reader, limit=64) != _EXTERNAL:
                        raise ValueError("incompatible desktop transport")
                    protocol = TASK_DIRECTORY_ALPN if self._routes else TASK_ALPN
                    await _send(writer, protocol.encode("ascii"), self._permitted.instance)
                    cert = self._permitted
                else:
                    tls = writer.get_extra_info("ssl_object")
                    cert = (self._lan.peer(writer) if self._lan is not None
                            else tls.getpeercert(binary_form=True))
                    if not cert:
                        raise PermissionError("no peer certificate")
                    protocol = tls.selected_alpn_protocol()
                    _require_protocol(protocol)
                inspect, authorize = self._inspect, self._authorize
                model = None
                if self._permitted is not None and cert not in self._permitted:
                    raise PermissionError("unlisted device")
                if protocol == TASK_DIRECTORY_ALPN:
                    await _send(writer, ",".join(self._routes).encode("ascii"))
                    model = (await _read(reader, limit=48)).decode("ascii")
                    inspect, authorize = self._routes[model]
                header = await _read(reader)
                can_reply = True
                while header in (_PROBE, _WARM) and inspect:
                    catalog = await inspect(cert)
                    authorized = True
                    stage = Rejection.SETTINGS
                    encoded = encode(catalog)
                    can_reply = False
                    await _send(writer, header, encoded)
                    if header == _PROBE:
                        return
                    loop = asyncio.get_running_loop()
                    timeout.reschedule(loop.time() + _WARM_SECONDS)
                    header = await _read(reader)
                    can_reply = True
                    timeout.reschedule(loop.time() + self._config.timeout)
                stage = Rejection.PROFILE
                offer = await _profile(reader, header)
                stage = Rejection.DENIED
                if model and offer.preferences and offer.preferences.model != model:
                    raise PermissionError("wrong model on grant")
                allowed = authorize(cert, offer)
                if isawaitable(allowed):
                    allowed = await allowed
                if allowed is not True:
                    raise PermissionError("RTC grant denied")
                authorized = True
                stage = Rejection.CODEC
                sdp = _sdp(await _read(reader), offer.grant, answer=False)
                scope = offer.grant.scope
                stage = Rejection.STALE
                if scope.epoch <= self._epochs.get(scope.session_id, -1):
                    raise PermissionError("replayed or retired RTC grant")
                stage = Rejection.BUSY
                if scope.session_id not in self._epochs and len(self._epochs) >= 65536:
                    raise BufferError("grant history full")
                if scope.session_id in self._active:
                    raise PermissionError("RTC session already active")
                self._active.add(scope.session_id)
                active_id = scope.session_id
                self._epochs[scope.session_id] = scope.epoch
                stage = Rejection.UNAVAILABLE
                peer = Server(offer, self._config, client=False)
                peer.deployment_model = model
                peer.device_id = sha256(cert).hexdigest() if isinstance(cert, bytes) else None
                peer.remote_description(sdp)
                answer = await peer.local_description()
                can_reply = False
                await _send(writer, _PROFILE, encode(offer), answer)
                await peer.wait_open()
                await _send(writer, b"ready")
                if await _read(reader) != b"ready" or self._closed:
                    raise ConnectionError("client did not confirm RTC")
                peer.bind_control(reader, writer)
                writer = None
                self._ready.put_nowait((offer, peer))
                self._peers.add(peer)
                peer.on_close = self._retire
                active_id = peer = None
        except Exception as exc:
            self.rejected += 1
            # Only a trusted policy can issue a typed reason after checking the
            # certificate allowlist. Other errors before approval stay generic.
            reason = (exc.reason if isinstance(exc, HandshakeRejected)
                      else stage if authorized else Rejection.DENIED)
            self.rejection_counts[reason.value] += 1
            if can_reply and writer is not None:
                with suppress(Exception):
                    await asyncio.wait_for(_send(writer, _REJECT + reason.value.encode("ascii")), .25)
        finally:
            self._tasks.discard(task)
            if active_id is not None:
                self._active.discard(active_id)
            if peer:
                await peer.close()
            if writer:
                await _finish(writer)

    def _retire(self, peer):
        self._peers.discard(peer)
        self._active.discard(peer.grant.scope.session_id)

    async def accept(self):
        while not self._closed:
            item = await self._ready.get()
            if item is None:
                break
            if not item[1].closed.is_set():
                return item
        raise ConnectionError("RTC listener closed")

    async def close(self):
        self._closed = True
        self._server.close()
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(peer.close() for peer in tuple(self._peers)))
        while not self._ready.empty():
            self._ready.get_nowait()
        self._ready.put_nowait(None)
        await self._server.wait_closed()


async def listen(*, host, port, tls, config, authorize, inspect=None,
                 routes=None, permitted=None, gate=None) -> Listener:
    """Select a single transport for this listener before accepting connections."""
    lan = gate if isinstance(gate, TrustedServer) else None
    external = isinstance(permitted, ExternalListener)
    if external:
        if tls is not None or gate is not None:
            raise ValueError("external desktop transport cannot use TLS settings")
    elif lan is None:
        _validate_tls(tls, False)
    else:
        lan.validate(tls)
        host = bind_address(host)
        if host != lan.host or permitted is not lan:
            raise ValueError("trusted listener requires its own local policy")
    if not callable(authorize):
        raise TypeError("an authorization policy is required")
    if routes and (permitted is None or not 1 <= len(routes) <= 16 or not all(map(valid_model_id, routes))):
        raise ValueError("invalid model directory or missing device allowlist")
    listener = Listener(config, authorize, inspect, routes, permitted, lan=lan)
    if external:
        listener._server = await asyncio.start_server(listener._incoming, host, port)
    elif gate is None:
        listener._server = await asyncio.start_server(
            listener._incoming, host, port, ssl=tls,
            ssl_handshake_timeout=config.timeout, ssl_shutdown_timeout=1)
    else:
        from .gate import Gate
        listener._server = await Gate.bind(host, port, listener._incoming, timeout=config.timeout,
                                           tls_for_peer=gate.tls_for_peer, registration=gate.registration, lan=lan)
    return listener
