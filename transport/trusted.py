"""Discover a server certificate once and pin it for subsequent TLS connections."""
import asyncio
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
import socket
import ssl

from .identity import _identity, _public, _store
from .records import finish, read, send

HELLO = b"skydivelight-server/1\n"


class ServerIdentityUnavailable(PermissionError):
    """No server identity was returned on the desktop port."""


def bind_address(host):
    return str(ip_address("127.0.0.1" if host == "localhost" else host))


async def resolve(host, port):
    """Use the same numeric address for certificate discovery and TLS."""
    try:
        return bind_address(host)
    except ValueError:
        pass
    results = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not results:
        raise OSError("no address for host")
    return results[0][4][0]


class TrustedServer:
    """Only this explicitly selected listener can admit an uncertified client."""
    def __init__(self, folder, network, protocols):
        self.host = bind_address(network["host"])
        name = network.get("server_name", network["host"])
        self.context, self.public = _identity(folder, name)
        _public(self.public)
        self.context.set_alpn_protocols(list(protocols))
        self._admitted = object()

    def tls_for_peer(self):
        return self.context

    def validate(self, context):
        if context is not self.context or context.protocol != ssl.PROTOCOL_TLS_SERVER:
            raise ValueError("wrong trusted listener context")

    async def registration(self, reader, writer):
        # Public discovery only. Never accept a pairing request or a desktop grant here.
        if await reader.readexactly(len(HELLO)) == HELLO:
            await send(writer, self.public)

    def peer(self, writer):
        self.validate(writer.get_extra_info("ssl_object").context)
        return self._admitted

    def __contains__(self, peer):
        return peer is self._admitted


class ServerPin:
    """A new endpoint gets its own server pin. No client key is generated."""
    def __init__(self, folder: Path, protocols):
        self.folder, self.protocols = folder, protocols

    @staticmethod
    async def _discover(address, port):
        reader, writer = await asyncio.open_connection(address, port)
        try:
            writer.write(HELLO)
            await writer.drain()
            return _public(await read(reader, limit=4096))
        except asyncio.IncompleteReadError as exc:
            raise ServerIdentityUnavailable("check desktop port and access mode") from exc
        finally:
            await finish(writer)

    async def open(self, host, port, name, timeout):
        address = await resolve(host, port)
        location = sha256(repr((host, port, name)).encode()).hexdigest()
        path = self.folder / (location + ".pem")
        try:
            pem = path.read_bytes()
            fresh = False
        except FileNotFoundError:
            pem = await self._discover(address, port)
            fresh = True
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cadata=pem.decode("ascii"))
        context.set_alpn_protocols(list(self.protocols))
        reader, writer = await asyncio.open_connection(
            address, port, ssl=context, server_hostname=name,
            ssl_handshake_timeout=timeout, ssl_shutdown_timeout=1)
        try:
            session = writer.get_extra_info("ssl_object")
            if (session.getpeercert(True) != ssl.PEM_cert_to_DER_cert(pem.decode("ascii"))
                    or session.selected_alpn_protocol() not in self.protocols):
                raise PermissionError("unrecognized desktop service or changed server identity")
            if fresh:
                self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                _store(path, pem)
            return reader, writer
        except BaseException:
            await finish(writer)
            raise
