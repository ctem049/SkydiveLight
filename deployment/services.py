"""Inference and ASR transports. Each configured URL selects one protocol."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import secrets
import stat

from transport.endpoints import TCP, tls_context
from transport.records import finish, read, send
from transport.gate import Gate
from transport.identity import _write
from transport.trusted import ServerPin, TrustedServer, bind_address


def deployment_lease(section, path, version):
    from inference.ipc.identity import require_field
    if isinstance(path, Path) and "lease" not in section:
        require_field("version", version)
        return local_lease(path)
    return section.get("lease")


def local_lease(path):
    """Share a random lease only between processes with the same private socket directory."""
    if not path.is_absolute() or not hasattr(os, "getuid"):
        raise ValueError("automatic lease requires a private absolute Unix socket")
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("automatic lease requires an owner-only directory")
    name = path.with_name(path.name + ".lease")
    try:
        entry = name.lstat()
    except FileNotFoundError:
        # Either peer may start first. Publish a complete file without replacing a concurrent writer.
        try:
            _write(name, secrets.token_hex(32).encode("ascii"))
        except FileExistsError:
            pass
        entry = name.lstat()
    if (not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.getuid()
            or entry.st_mode & 0o077 or entry.st_size != 64):
        raise ValueError("invalid private lease file")
    value = name.read_text(encoding="ascii")
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid private lease value")
    return value


def manual(settings):
    keys = ("ca", "certificate", "key")
    if all(settings.get(k) for k in keys):
        return True
    if any(k in settings for k in keys):
        raise ValueError("explicit mutual TLS requires ca, certificate and key together")
    return False


def store(role):
    return Path.home() / ".skydivelight" / "services" / role


@dataclass(frozen=True)
class LANAddress:
    tls_required = True
    host: str
    port: int
    server_name: str
    role: str

    async def open(self):
        pin = ServerPin(store(self.role) / "pins", (protocol(self.role),))
        return await pin.open(self.host, self.port, self.server_name, 8)


def protocol(role):
    return f"skydivelight-{role}/1"


@dataclass
class ExternalService:
    """Exchange the role before sending inference requests or audio to an external stream."""
    host: str
    port: int
    role: str
    tls_required = False

    @property
    def greeting(self):
        return protocol(self.role).encode("ascii")

    async def open(self):
        async with asyncio.timeout(8):
            reader, writer = await asyncio.open_connection(self.host, self.port)
            try:
                await send(writer, self.greeting)
                if await read(reader, limit=64) != self.greeting:
                    raise ValueError("unexpected service role")
                return reader, writer
            except BaseException:
                await finish(writer)
                raise

    @asynccontextmanager
    async def listen(self, accept):
        async def checked(reader, writer):
            try:
                async with asyncio.timeout(8):
                    if await read(reader, limit=64) != self.greeting:
                        return
                    await send(writer, self.greeting)
            except (asyncio.IncompleteReadError, ConnectionError, TimeoutError, ValueError):
                return
            else:
                await accept(reader, writer)
            finally:
                await finish(writer)

        limit = 2048 if self.role == "asr" else 65536
        async with await asyncio.start_server(checked, self.host, self.port, limit=limit) as server:
            yield server


def external(address: TCP, settings, role):
    if {"ca", "certificate", "key", "server_name"} & settings.keys():
        raise ValueError("tcp:// cannot use TLS settings")
    return ExternalService(address.host, address.port, role)


class LANListener:
    tls_required = True

    def __init__(self, host, port, role, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("invalid service identity")
        self.host = bind_address(host)
        self.port = port
        self.protocol = protocol(role)
        self.limit = 2048 if role == "asr" else 65536
        label = sha256(repr((self.host, port, name)).encode()).hexdigest()
        self.trust = TrustedServer(store(role) / label, dict(host=host, server_name=name),
                                   (self.protocol,))

    @asynccontextmanager
    async def listen(self, accept):
        async def checked(reader, writer):
            try:
                self.trust.peer(writer)
                tls = writer.get_extra_info("ssl_object")
                if tls.selected_alpn_protocol() == self.protocol:
                    await accept(reader, writer)
            finally:
                writer.close()

        gate = await Gate.bind(self.host, self.port, checked, tls_for_peer=self.trust.tls_for_peer,
                               registration=self.trust.registration, timeout=8, lan=self.trust,
                               limit=self.limit)
        try:
            yield gate
        finally:
            gate.close()
            await gate.wait_closed()


def listener(target, settings, role):
    if isinstance(target, TCP):
        return external(target, settings, role)
    host, port = target
    if manual(settings):
        return host, port, tls_context(settings)
    return LANListener(host, port, role, settings.get("server_name", host))
