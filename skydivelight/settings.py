"""Merge explicit options into the existing role TOML format. No implicit config search."""
from ipaddress import ip_address
import os
from pathlib import Path
from transport.endpoints import address, DesktopAddress, TCP

# Matches the verified wheel installed by tools/quickstart.py.
ENGINE_VERSION = "0.36.0rc1.dev694+g63e71198a"
DAILY_VERSION = "0.1.dev26393+gf247de72b"


def home():
    return Path(os.getenv("SKYDIVELIGHT_HOME") or Path.home() / ".skydivelight").expanduser().resolve()


def set_values(table, **items):
    table.update({k: v for k, v in items.items() if v is not None})


def defaults(table, **items):
    for key, value in items.items():
        table.setdefault(key, value)


def source(args):
    from deployment.config import read_config
    return read_config(args.config.resolve()) if args.config else {}


def location(value):
    url = value if "://" in value else "tcp://" + value
    address(url)
    return url


def authority(host, port):
    return DesktopAddress(host, port).authority


def bind(section, host, port, default_port, *, desktop=False):
    """Do not reinterpret a TLS address as clear text when overriding a port."""
    if "socket" in section or str(section.get("url", "")).startswith("unix://"):
        if host is not None or port is not None:
            raise ValueError("cannot override a socket with --host/--port")
        return
    scheme = "skydivelight" if desktop else "tcp"
    if "url" in section:
        if {"host", "port"} & section.keys():
            raise ValueError("conflicting bind addresses")
        url = section["url"]
        if desktop:
            ep = DesktopAddress.parse(url)
        else:
            ep = address(url)
        scheme = url.split("://")[0] if "://" in url else scheme
        if isinstance(ep, tuple):
            ep = TCP(*ep)
        old_host, old_port = ep.host, ep.port
    else:
        old_host = section.pop("host", "127.0.0.1")
        old_port = section.pop("port", default_port)
    addr = authority(host if host is not None else old_host, port if port is not None else old_port)
    section["url"] = scheme + "://" + addr
    address(section["url"], desktop=desktop)


def loopback(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def credential(section, file, *, preview=False):
    """On Linux use the same owner-only lease implementation as Unix sockets."""
    if "socket" in section and "url" in section:
        raise ValueError("choose a socket or a network address")
    ep = address(section["url"]) if "url" in section else Path(section["socket"])
    if file:
        if not preview:
            import stat
            if not file.is_file() or file.stat().st_size > 4096:
                raise ValueError("expected a short lease file")
            if os.name == "posix" and file.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                raise ValueError("use an owner-only lease file (chmod 600)")
            section["lease"] = file.read_text(encoding="utf-8").strip()
        else:
            section["lease"] = "<lease-file>"
    elif not section.get("lease") and not isinstance(ep, Path):
        host, port = (ep.host, ep.port) if isinstance(ep, TCP) else ep
        if not loopback(host):
            raise ValueError("non-loopback inference requires --lease-file on both hosts")
        if preview:
            section["lease"] = "<local>"
        else:
            from deployment.services import local_lease
            folder = home() / "run"
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            section["lease"] = local_lease(folder / f"engine-{port}")
    elif preview and isinstance(ep, Path) and "lease" not in section:
        section["lease"] = "<socket>"
    if "lease" in section and not section["lease"]:
        raise ValueError("empty inference lease")


def desktop(config, args):
    from deployment.config import configure_access, _check_desktop
    network = config["network"]
    if args.access:
        access = config.setdefault("access", {})
        if args.access == "external" and access.get("mode") in ("manual", "trusted"):
            raise ValueError("refusing to downgrade a TLS desktop configuration")
        access["mode"] = args.access
    if args.rtc_library:
        config["rtc"]["library"] = str(args.rtc_library.resolve())
    _check_desktop(config)
    path = args.config.resolve() if args.config else home() / (args.role + ".toml")
    configure_access(config, path)
    if "url" in network:
        DesktopAddress.parse(network["url"])
    return config


def public(config):
    if isinstance(config, dict):
        return {k: ("<redacted>" if k in {"lease", "key", "credential", "ice_servers"} else public(v))
                for k, v in config.items() if not k.startswith("_")}
    if isinstance(config, list):
        return [public(v) for v in config]
    return config
