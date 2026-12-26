"""Validate public endpoint syntax and construct authenticated TLS contexts."""
import ipaddress
from dataclasses import dataclass
from pathlib import Path
import re
import ssl
from urllib.parse import unquote, urlsplit


@dataclass(frozen=True)
class TCP:
    host: str
    port: int


def tls_url(value):
    """Use the same scheme policy for file, UI and command-line addresses."""
    return isinstance(value, str) and value.strip().lower().startswith("tls://")


def address(url, *, desktop=False):
    """A Unix path, an external TCP endpoint or a TLS endpoint."""
    if (not isinstance(url, str) or not url or not url.isascii()
            or any(c in url for c in "\\@?#") or any(not 32 < ord(c) < 127 for c in url)):
        raise ValueError("invalid endpoint URL")
    value = urlsplit(url)
    if value.scheme == "unix" and not desktop:
        if value.netloc or not value.path.startswith("/") or value.path.startswith("//"):
            raise ValueError("expected unix:///absolute/path")
        if re.search(r"%(?![0-9A-Fa-f]{2})", value.path):
            raise ValueError("invalid Unix socket path encoding")
        path = unquote(value.path, errors="strict")
        if path.startswith("//") or "\\" in path or any(ord(c) < 32 for c in path):
            raise ValueError("invalid Unix socket path")
        if Path(path[1:]).drive and re.match(r"^/[A-Za-z]:/", path):
            path = path[1:]
        return Path(path)
    if "%" in url:
        raise ValueError("invalid endpoint URL")
    if (value.scheme not in (("skydivelight", "tls") if desktop else ("tls", "tcp"))
            or value.path not in ("", "/") or not value.hostname or value.netloc.endswith(":")):
        raise ValueError("expected a stream URL")
    host = value.hostname
    if ":" in host:
        ipaddress.IPv6Address(host)
        if not re.fullmatch(r"\[[^]]+\](:[0-9]+)?", value.netloc):
            raise ValueError("invalid IPv6 authority")
    elif not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", x)
                 for x in host.split(".")):
        raise ValueError("invalid host")
    port = 7443 if desktop and value.port is None else value.port
    if not port:
        raise ValueError("explicit nonzero port required")
    return TCP(host, port) if value.scheme == "tcp" else (host, port)


@dataclass(frozen=True, slots=True)
class DesktopAddress:
    """Editable location only. TLS credentials and the configured identity remain outside the UI."""
    host: str
    port: int

    @property
    def authority(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host}:{self.port}"

    @property
    def url(self):
        return f"skydivelight://{self.authority}"

    @classmethod
    def parse(cls, text, *, allow_tls_url=True):
        if not isinstance(text, str):
            raise ValueError("expected a server address")
        value = text.strip()
        if not allow_tls_url and tls_url(value):
            raise ValueError("choose TLS in the deployment configuration")
        if "://" not in value:
            value = "skydivelight://" + value
        return cls(*address(value, desktop=True))


def validate_tls(tls, client):
    if (not isinstance(tls, ssl.SSLContext) or tls.verify_mode != ssl.CERT_REQUIRED
            or (client and not tls.check_hostname)):
        raise ValueError("RTC signaling requires mutual TLS and server hostname verification")


def tls_context(section, *, client=False):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT if client else ssl.PROTOCOL_TLS_SERVER)
    ctx.verify_mode = ssl.CERT_REQUIRED
    trust = section["ca"]
    if not trust:
        raise ValueError("manual mutual TLS requires a nonempty CA trust store")
    for path in trust if isinstance(trust, tuple) else (trust,):
        ctx.load_verify_locations(cafile=path)
    ctx.load_cert_chain(section["certificate"], section["key"])
    return ctx
