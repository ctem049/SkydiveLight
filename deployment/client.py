"""Independent device settings and trusted model destinations. No native imports."""
from copy import deepcopy
from functools import cached_property, partial
import sys

from client.application import DesktopApplication, local_options, resolve_application, run_application
from client.platform import DesktopBackend
from client.session.headless import HeadlessSelection, run_headless
from client.session.options import CLIENT_FLAGS, DevicePolicy, SessionCallbacks, SessionSettings
from shared.actions.dialects import SHORT_JS
from shared.protocol.desktop import WINDOWS
from shared.protocol.preferences import LANGUAGES
from transport import Connection, connect

from .addresses import destinations
from .access import external_options, trusted_channel
from .common import arguments, transport


def _snapshot(config):
    """One private copy for lazy connections and device factories across all grants."""
    config = deepcopy(config)
    config["client"] = {**CLIENT_FLAGS, **config["client"]}
    return config


def _addresses(routes, config):
    """UI address history is scoped to the configured model and trust roots."""
    stores = config.get("_trusted", {})
    mode = config.get("access", {}).get("mode", "trusted" if stores else "manual")
    addresses = {}
    for name, route in routes.items():
        network = route.network
        if "host" in network and "port" in network:
            location = route.location
            scope = (name, route.model, location.url, mode, str(stores.get(name)),
                     network.get("server_name"), route.fixed_identity, str(network.get("ca")),
                     str(network.get("certificate")))
            addresses[name] = (location, scope)
    return addresses


def _gui_options(config, policy, application=None):
    schema = local_options(policy.options.platform, application)
    return schema.from_local(config["client"], policy.options)


def client_options(config):
    """Resolve the configured device policy before opening any hardware."""
    policy = DevicePolicy.from_config(config)
    # Offline inspection uses the same four file overrides without loading a driver.
    SessionSettings.from_local(config["client"]).resolve()
    local = _gui_options(config, policy)
    return policy.select(local.action_protocol, local=local), local


def client_transport(config, destination, *, route_name=None):
    network = destination.network
    name = route_name if route_name is not None else config.get("client", {}).get("deployment")
    if config.get("access", {}).get("mode") == "external":
        return dict(**external_options(config, network), external=True)
    if config.get("_trusted"):
        return trusted_channel(config, network, name)
    return dict(**transport(dict(config, network=network), client=True),
                pin_preflight=False,
                server_hostname=network.get("server_name") or network["host"])


class ClientLaunch:
    """Own the local route snapshot. A GUI or one headless grant owns its connections."""

    def __init__(self, config):
        self.config = _snapshot(config)
        self.app = self.config["client"]

    @cached_property
    def routes(self):
        # Reject unknown platforms and invalid owner selections before reading routes.
        return destinations(self.config)

    def open_channel(self, key, *, pin=False, prepared=None):
        name, location, *selection = key
        route = self.routes[name].at(location)
        if selection and route.model and route.model != selection[0]:
            raise PermissionError("configured model is pinned")
        options = prepared or client_transport(self.config, route, route_name=name)
        if pin or prepared is None:
            options = options | {"pin_preflight": True}
        if model := route.model or (selection and selection[0]):
            options = options | {"model": model}
        return Connection(**options)

async def launch_headless(config, grant, backend: DesktopBackend, *, selection: HeadlessSelection,
                          callbacks: SessionCallbacks = SessionCallbacks()):
    """One owner-confirmed device on one configured route. Never load the GUI or a native driver."""
    start = ClientLaunch(config)
    if start.app["preflight"] is not True or not grant.video:
        raise PermissionError("headless sessions require preflight and a local video grant")
    settings = selection.configured(start.config)
    if selection.profile.dialect != SHORT_JS.name:
        raise ValueError("The Desktop Client requires short_js")
    name = start.app.get("deployment")
    expected = start.routes[name].model
    if expected is not None and expected != selection.model:
        raise PermissionError("different deployment model")
    # The pin lasts for this session only.
    open_channel = partial(start.open_channel, (name, None, selection.model), pin=True)
    return await run_headless(grant, backend, open_channel=open_channel, selection=selection,
                              callbacks=callbacks, settings=settings)


def launch(config, *, prefer_config=False, language_override: str | None = None,
           application: DesktopApplication | None = None,
           applications: tuple[DesktopApplication, ...] = ()):
    if language_override is not None:
        if language_override not in LANGUAGES:
            raise ValueError("unsupported language")
        config = dict(config, client=dict(config["client"], language=language_override))
    start = ClientLaunch(config)
    # The Finder panel chooses the configuration and native target at runtime.
    # Explicit application bindings (including the synthetic demo) always win.
    if (application is None and not applications and sys.platform == "darwin"
            and start.app.get("platform") == "macos"):
        if "network" not in config or start.app["preflight"] is not True:
            raise ValueError("macOS native panel requires a network and preflight")
        from .macos.skydivelight import launch as launch_macos
        return launch_macos(config)
    application = resolve_application(start.app.get("platform", WINDOWS.platform), application=application,
                                      applications=applications)
    caps = application.capabilities
    policy = DevicePolicy.from_config(start.config, capabilities=caps)
    if caps is not None and "canvas" not in caps.features:
        start.app.setdefault("transport", "source")
    local = _gui_options(start.config, policy, application)
    addresses = _addresses(start.routes, start.config)
    direct = None in start.routes and (not start.app["preflight"] or None not in addresses)
    connection = client_transport(start.config, start.routes[None]) if direct else None

    async def open_direct(offer):
        return await connect(offer, **connection)

    run_application(application, start.config.get("encoder", {}), start.app,
                    models={k: r.model for k, r in start.routes.items()}, addresses=addresses,
                    policy=policy, local=local, open_channel=partial(start.open_channel, prepared=connection),
                    direct_connect=open_direct if direct else None,
                    prefer_config=prefer_config, prefer_language=language_override is not None)


def main(*, applications=()):
    _, config, prefer_config = arguments("client")
    launch(config, prefer_config=prefer_config, applications=applications)


if __name__ == "__main__":
    main()
