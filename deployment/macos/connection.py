"""AppKit chooses a target after loading a configuration. Each grant gets a fresh channel."""
from dataclasses import replace

from client.defaults import DIRECT_ADDRESS, SHOW_CURSOR
from client.app import callbacks_for
from client.app.preferences import LocalOptions
from client.media.av import AvEncoder
from client.platform.macos.session import CAPABILITIES, MacBackend
from client.session.connection import SelectedConnection
from client.session.device import check_model, run_plan
from client.session.options import DevicePolicy, SessionSettings, configured_target
from deployment.client import ClientLaunch
from deployment.config import configure_access
from shared.protocol.desktop import selection_error
from shared.protocol.failures import HandshakeRejected, Rejection
from shared.protocol.preferences import MODELS
from transport.endpoints import DesktopAddress


def check_catalog(catalog, route, protocol, grant=None):
    if reason := selection_error(catalog, "macos", protocol):
        raise HandshakeRejected(reason)
    if not route.model and catalog.defaults.model not in MODELS:
        raise PermissionError("extension model requires a local pin")
    check_model(route.model, catalog.defaults)
    if grant:
        if grant.input and not catalog.defaults.stream_type:
            raise HandshakeRejected(Rejection.ACTIONS)
        if grant.audio and not catalog.audio:
            raise HandshakeRejected(Rejection.AUDIO)
        if grant.input and not catalog.input or grant.overlay and not catalog.overlay:
            raise HandshakeRejected(Rejection.DENIED)


class ConnectionManager(ClientLaunch):
    @classmethod
    def direct(cls, directory, *, trusted=False):
        """Open a server address without writing a TOML file."""
        from client.platform.macos.bridge import library_path
        config = dict(client=dict(platform="macos"),
                      network=dict(url=DIRECT_ADDRESS),
                      rtc=dict(library=str(library_path("libdatachannel.dylib"))))
        if trusted:
            config["access"] = {"mode": "trusted"}
        configure_access(config, directory / "direct.toml")
        return cls(config)

    def __init__(self, config):
        super().__init__(config)
        self.policy = DevicePolicy.from_config(self.config, capabilities=CAPABILITIES)
        self.target = configured_target(self.app)
        if self.policy.options.platform != "macos" or not self.app["preflight"]:
            raise ValueError("macOS requires a preflight")
        if self.target is not None and self.target not in CAPABILITIES.targets:
            raise ValueError("unknown macOS target")
        if type(self.app.get("show_cursor", SHOW_CURSOR)) is not bool:
            raise ValueError("invalid cursor setting")
        self.local = LocalOptions.from_local(self.app, self.policy.options)
        self.settings = SessionSettings.from_local(self.app)
        self.budgets = self.settings.resolve()
        self.encoder = AvEncoder(**self.config.get("encoder", {}))
        self.channels = SelectedConnection(self.channel)
        self._checked = self._checking = None
        self.models = ()

    def location(self, route, text):
        destination = self.routes[route]
        if route is not None:
            return destination.location
        return DesktopAddress.parse(text, allow_tls_url=self.config.get("access", {}).get("mode") != "external")

    @property
    def checked_peer(self):
        return self._checked[3][-1] if self._checked else None

    @property
    def checked_endpoint(self):
        return self._checked[0] if self._checked else None

    def channel(self, endpoint):
        return self.open_channel(endpoint, pin=True)

    async def close(self):
        self._checked = self._checking = None
        await self.channels.close()

    async def inspect(self, route, protocol, *, location=None, model=None):
        self._checked = None
        self.models = ()
        token = self._checking = object()
        endpoint = (route, location, model) if model else (route, location)
        destination = self.routes[route]
        try:
            if protocol != self.local.action_protocol:
                raise ValueError("expected short_js")
            if location is not None and self.location(route, location.authority) != location:
                raise PermissionError("different deployment address")
            if model is not None and (destination.model or model not in MODELS):
                raise PermissionError("model selection unavailable")
            try:
                catalog = await self.channels.inspect(endpoint, warm=self.local.warm_check)
            finally:
                # The authenticated directory can be available even if the chosen engine is down.
                if self._checking is token and not destination.model:
                    self.models = tuple(m for m in self.channels.models(endpoint) if m in MODELS)
            check_catalog(catalog, destination, protocol)
            check_model(model, catalog.defaults)
            await self.encoder.probe()
            peer = self.channels.identity(endpoint)
            if self._checking is not token or not peer:
                raise HandshakeRejected(Rejection.STALE)
            self._checked = endpoint, protocol, catalog, peer
            return catalog
        except BaseException:
            if self._checking is token:
                await self.close()
            raise

    async def start(self, grant, view, *, target, route, protocol, microphone, preferences, control,
                    paste=False, mapping=None):
        if not self._checked or self.checked_endpoint[0] != route or self._checked[1] != protocol:
            raise PermissionError("check the selected deployment before starting")
        endpoint, _, catalog, peer = self._checked
        self._checked = None
        if (self.target is not None and self.target != target.kind
                or grant.overlay and not self.app["allow_overlay"]
                or paste and not (grant.input and self.policy.options.type_paste)):
            raise HandshakeRejected(Rejection.DENIED)
        check_catalog(catalog, self.routes[route], protocol, grant)
        check_model(self.routes[route].model, preferences, catalog)
        catalog.check(preferences)
        local = replace(self.local, action_protocol=protocol, type_paste=paste)
        options = self.policy.select(protocol, local=local)
        backend = MacBackend(target, protocol, self.encoder, microphone, self.app.get("show_cursor", SHOW_CURSOR),
                             control.registered, mapping)
        selection = view.selection
        if selection and (selection.endpoint != endpoint or selection.selected != preferences
                          or selection.local != local or selection.microphone != microphone
                          or selection.layout != backend.layout()):
            raise HandshakeRejected(Rejection.STALE)
        callbacks = replace(callbacks_for(grant, view), bind_local=control.bind)
        plan = self.budgets.for_grant(
            grant, options, self.settings, manual_priority=local.manual_priority,
            transport="source" if target.kind == "window" else local.transport,
            persistent_marks=self.app["persistent_marks"])

        async def connect(offer):
            # The shared session binds the emergency stop before this network wait.
            current = await self.channels.inspect(endpoint, warm=local.warm_check)
            if not peer or peer != self.channels.identity(endpoint):
                raise HandshakeRejected(Rejection.STALE)
            check_catalog(current, self.routes[route], protocol, grant)
            offer.check_catalog(current)
            backend.identity.check()
            return await self.channels.connect(endpoint, offer)

        try:
            return await run_plan(
                grant, backend, plan, opener=connect, callbacks=callbacks,
                preferences=preferences, catalog=catalog, identity=backend.identity,
                confirmed_target=(backend.describe(options), backend.layout()),
                capabilities=CAPABILITIES)
        finally:
            await self.close()
