"""Resolve operator-supplied desktop routes and resident targets."""
from dataclasses import dataclass, replace
from pathlib import Path

from shared.protocol.preferences import MODELS, valid_model_id
from transport.endpoints import TCP, DesktopAddress, address, tls_context
from .config import load


def desktop_network(section):
    network = dict(section)
    if unknown := network.keys() - {"host", "port", "url", "server_name", "certificate", "key", "ca"}:
        raise ValueError(f"unknown desktop network settings: {sorted(unknown)}")
    if "url" in network:
        if "host" in network or "port" in network:
            raise ValueError("configure either url or host/port")
        location = DesktopAddress.parse(network.pop("url"))
        host, port = location.host, location.port
        network.update(host=host, port=port)
        network.setdefault("server_name", host)
    if "server_name" in network and not network["server_name"]:
        raise ValueError("explicit server identity cannot be empty")
    return network


@dataclass(frozen=True, slots=True)
class Destination:
    model: str | None
    network: dict
    fixed_identity: bool = False

    @property
    def location(self):
        return DesktopAddress(self.network["host"], self.network["port"])

    def at(self, location):
        if location is None or location == self.location:
            return self
        network = dict(self.network, host=location.host, port=location.port)
        if not self.fixed_identity:
            network["server_name"] = location.host
        return replace(self, network=network)


def destinations(config):
    """Only local configuration can supply addresses, TLS identities and model pins."""
    from client.defaults import PREFLIGHT

    app, network = config["client"], desktop_network(config["network"])
    preflight = app.get("preflight", PREFLIGHT)
    selected = app.get("deployment")
    expected = app.get("expected_model")
    if "deployments" not in config:
        if selected is not None or expected is not None and expected not in MODELS:
            raise ValueError("unknown deployment or model")
        if expected and not preflight:
            raise ValueError("model verification requires preflight")
        return {None: Destination(expected, network, "server_name" in config["network"])}

    routes = config["deployments"]
    if not isinstance(routes, dict) or type(selected) is not str or selected not in routes:
        raise ValueError("select a configured client.deployment")
    if expected is not None or not preflight:
        raise ValueError("named deployments require preflight and their own model pins")
    result = {}
    for name, route in routes.items():
        if (type(name) is not str or not name.strip() or name != name.strip()
                or not name.isprintable() or len(name) > 48 or not isinstance(route, dict)
                or not valid_model_id(route.get("model"))
                or set(route) - {"model", "url", "host", "port", "server_name", "ca", "certificate", "key"}):
            raise ValueError("invalid named deployment")
        # Resolve the destination first, then derive a TLS name only if neither
        # the route nor the common network table explicitly pins one.
        override = desktop_network({k: v for k, v in route.items() if k != "model"})
        address = network | override
        fixed = "server_name" in route or "server_name" in config["network"]
        if "server_name" not in route:
            address["server_name"] = config["network"].get("server_name", address.get("host"))
        if (any(not isinstance(address.get(k), str) or not address[k].strip()
                for k in ("host", "server_name"))
                or type(address.get("port")) is not int or not 1 <= address["port"] <= 65535):
            raise ValueError("invalid deployment address")
        result[name] = Destination(route["model"], address, fixed)
    return result


def endpoint(section, role='inference'):
    """Provider addresses share TLS configuration, never desktop permissions."""
    from inference.ipc.network import TLSAddress

    if "socket" in section:
        if "url" in section:
            raise ValueError("ambiguous socket and url")
        addr = Path(section["socket"])
    else:
        addr = address(section["url"])
    if isinstance(addr, Path):
        if {"ca", "certificate", "key", "server_name"} & section.keys():
            raise ValueError("Unix endpoint does not use TLS credentials")
        return addr
    from .services import LANAddress, external, manual
    if isinstance(addr, TCP):
        return external(addr, section, role)
    host, port = addr
    name = section.get("server_name", host)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("invalid service identity")
    if not manual(section):
        return LANAddress(host, port, name, role)
    return TLSAddress(host, port, name,
                      section["ca"], section["certificate"], section["key"])
