"""skydivelight desktop transport and configuration."""
import argparse
from pathlib import Path


from .addresses import desktop_network
from .config import load
from transport.endpoints import tls_context, tls_url
from transport import RtcConfig
from transport.signaling import CATALOG_PROTOCOLS, SINGLE_PROTOCOLS


def transport(config, *, client):
    """Explicit mTLS configuration only. Server-pinned endpoints have their own transport policy."""
    if config.get("_trusted"):
        raise ValueError("use the selected desktop transport for trusted mode")
    section = desktop_network(config["network"])
    tls = tls_context(section, client=client)
    tls.set_alpn_protocols(list(CATALOG_PROTOCOLS if client or config.get("models") else SINGLE_PROTOCOLS))
    rtc = RtcConfig(**({"media_reports": True} | config["rtc"]))
    return dict(host=section["host"], port=section["port"], tls=tls, config=rtc)


def arguments(role=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if role is None:
        parser.add_argument("role", choices=("client", "server"))
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--url", help="Override a single configured desktop endpoint")
    args = parser.parse_args()
    role = role or args.role
    path = args.config or Path.home() / ".skydivelight" / (role + ".toml")
    if role == "client" and args.config is None and not path.exists():
        # A first Windows launch only needs the two installed native libraries.
        from client.defaults import DIRECT_ADDRESS
        from .config import configure_access
        config = dict(network=dict(url=DIRECT_ADDRESS),
                      rtc=dict(library=str(path.parent / "native/datachannel.dll")),
                      client=dict(platform="windows", target="desktop",
                                  capture_library=str(path.parent / "native/skydivelight_capture.dll")))
        configure_access(config, path)
    else:
        config = load(path)
    if args.url:
        if "deployments" in config:
            parser.error("choose a named deployment instead of overriding its identity")
        network = config["network"]
        for key in ("host", "port"):
            network.pop(key, None)
        if tls_url(args.url) and config["access"]["mode"] == "external":
            parser.error("select trusted or manual TLS in the configuration for a tls:// URL")
        network["url"] = args.url
    return role, config, bool(args.url)
