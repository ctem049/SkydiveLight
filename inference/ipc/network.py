"""Configured stream endpoints. No address is ever discovered from a peer."""
from dataclasses import dataclass, field
import asyncio
import ssl
from typing import Protocol, runtime_checkable


@runtime_checkable
class NetworkAddress(Protocol):
    """A network endpoint supplied by the deployment."""
    host: str
    port: int
    tls_required: bool

    async def open(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]: ...


@dataclass(frozen=True)
class TLSAddress:
    tls_required = True
    host: str
    port: int
    server_name: str
    ca: str
    certificate: str
    key: str = field(repr=False)

    def __post_init__(self):
        if (not self.host or not self.server_name or not self.ca or not self.key
                or not self.certificate or type(self.port) is not int or not 0 < self.port < 65536):
            raise ValueError("missing TLS address, identity or trust settings")

    def context(self):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(self.ca)
        context.load_cert_chain(self.certificate, self.key)
        return context

    async def open(self):
        context = await asyncio.to_thread(self.context)
        return await asyncio.open_connection(
            self.host, self.port, ssl=context, server_hostname=self.server_name,
            ssl_handshake_timeout=8, ssl_shutdown_timeout=2)


@dataclass(frozen=True)
class Clock:
    """Translate server monotonic timestamps into the caller's time domain."""
    offset: int = 0
    uncertainty: int = 0

    @classmethod
    def measured(cls, sent, received, replied, now):
        if not sent <= now or not received <= replied:
            raise ConnectionError("invalid clock sample")
        return cls(((received - sent) + (replied - now)) // 2,
                   max(0, (now - sent) - (replied - received)) // 2)

    def outgoing(self, value):
        return max(1, value + self.offset) if value is not None else None

    def local(self, packet):
        # Convert timestamps once, including the terminal receipt. Durations and
        # any JSON inside a tool argument are never translated.
        for key in ("sent_ns", "boundary_ns", "applied_ns", "offered_ns",
                    "first_public_ns", "ended_ns", "received_ns"):
            if packet.get(key) is not None:
                packet[key] -= self.offset
        for key in ("event", "last", "result", "progress"):
            if isinstance(packet.get(key), dict):
                self.local(packet[key])
        for row in packet.get("revisions", ()):
            self.local(row)
        return packet
