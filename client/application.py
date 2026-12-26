"""Trusted GUI bindings. Configuration only selects a platform, never an import path."""
import asyncio
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, Protocol

from client.diagnostics import cleanup_step
from client.input import Rect
from client.platform import BackendCapabilities, DesktopBackend
from client.platform.target import TargetIdentity
from client.session.connection import SelectedConnection
from client.session.options import DevicePolicy, SessionSettings, check_microphone, configured_target
from shared.events import Grant
from client.registry import INSTALLED
from shared.protocol.desktop import PLATFORMS, DesktopProfile
from shared.protocol.preferences import DEFAULT_LANGUAGE
from .defaults import MICROPHONE

if TYPE_CHECKING:
    from client.app import Start
    from client.app._microphones import DirectMicrophone
    from client.app.preferences import LocalOptions, ProfileSettings, SessionSelection


@dataclass(frozen=True, slots=True)
class LocalAdmission:
    """Picker facts and policy, held locally for one selected target. No grant."""
    capabilities: BackendCapabilities
    policy: DevicePolicy
    identity: TargetIdentity
    target: str
    persistent_marks: bool

    def gaps(self, local, *, input, overlay):
        caps = self.capabilities
        missing = set()
        if input:
            opts = self.policy.select(local.action_protocol, local=local)
            missing.update(caps.input_gaps(opts, manual_priority=local.manual_priority,
                                           timeline=opts.timeline, game_mode=opts.game_mode,
                                           extra_keys=opts.extra_keys))
        if overlay and self.persistent_marks and "persistent_marks" not in caps.features:
            missing.add("persistent_marks")
        if self.target == "desktop" and local.transport == "canvas" and "canvas" not in caps.features:
            missing.add("canvas")
        return missing


class LocalPanel(Protocol):
    """Keep the panel open until its last SessionView has stopped and drained."""
    def __call__(self, start: "Start", /, *, target_name: str, peer_name: str,
                 expected_model: str | None, microphone_name: str | None, language: str,
                 allow_overlay: bool, overlay_target: object, settings: "ProfileSettings | None",
                 persistent_marks: bool, direct_audio: "DirectMicrophone | None" = None) -> None: ...


class LocalDevices(Protocol):
    """A front end may enumerate and probe before a grant, never capture or inject."""
    labels: tuple[str, str]
    layout: Callable[[], tuple[Rect, ...]] | None
    target: object
    full_desktop: bool

    def scope(self) -> tuple: ...
    async def probe(self) -> None: ...
    def backend(self, grant: Grant, controls: "LocalOptions", selection: "SessionSelection | None",
                microphone: object | None) -> DesktopBackend: ...


class Microphones(Protocol):
    """Optional local discovery. A confirmed identity is checked again on each grant."""
    def initial_microphone(self) -> tuple | None:
        """Return cached choices and selection, or None to defer to the local panel."""
        ...
    def microphones(self) -> tuple: ...


def microphone_port(devices, *, requested) -> Microphones | None:
    initial = callable(getattr(devices, "initial_microphone", None))
    refresh = callable(getattr(devices, "microphones", None))
    if initial and refresh:
        return devices
    if initial or refresh or requested:
        raise TypeError("requested microphone requires enumeration and identity recheck")
    return None


@dataclass(frozen=True, slots=True)
class DesktopApplication:
    """Trusted Python binding. Neither the file nor the peer names importable code."""
    platform: str
    devices: Callable[[dict, dict], LocalDevices]
    run_panel: LocalPanel
    preferences: "type[LocalOptions] | None" = None
    settings: type[SessionSettings] = SessionSettings
    # Optional, local upper bound for the selected target. Rechecked at backend.open.
    capabilities: BackendCapabilities | None = None
    visible: frozenset[str] | None = None

    def __post_init__(self):
        if self.platform not in PLATFORMS or not callable(self.devices) or not callable(self.run_panel):
            raise ValueError("invalid local application binding")
        if self.capabilities is not None and (not isinstance(self.capabilities, BackendCapabilities)
                                              or self.capabilities.platform != self.platform):
            raise ValueError("invalid application capabilities")
        if not issubclass(self.settings, SessionSettings):
            raise TypeError("expected local session settings")
        if self.preferences is not None:
            from client.app.preferences import LocalOptions
            if not issubclass(self.preferences, LocalOptions):
                raise TypeError("expected local UI preferences")


def local_options(platform, application=None):
    """Only local bindings select the preference schema. Files contain values only."""
    if application is not None and application.preferences is not None:
        return application.preferences
    if platform in INSTALLED:
        return INSTALLED[platform].preferences()
    from client.app.preferences import LocalOptions
    return LocalOptions


def resolve_application(platform, *, application=None, applications=()):
    """An explicit binding overrides built-ins. Additional registrations are invocation-local."""
    if application is not None:
        if applications or not isinstance(application, DesktopApplication) or application.platform != platform:
            raise ValueError("application and device platforms differ or selection is ambiguous")
        return application
    local = {}
    for app in applications:
        if not isinstance(app, DesktopApplication):
            raise TypeError("expected a trusted DesktopApplication")
        if app.platform in local or app.platform in INSTALLED:
            raise ValueError("duplicate application platform")
        local[app.platform] = app
    if platform in local:
        return local[platform]
    if platform not in INSTALLED:
        raise ValueError(f"No native panel installed for {platform}")
    return INSTALLED[platform].application()


def _show_application(application, devices, app, start, *, loop, local, models,
                     addresses, prefer_config, prefer_language, channels, audio, admission):
    """Own the settings window and its probes. The caller owns transport shutdown."""
    from client.app.preferences import ProfileSettings
    from client.app._microphones import DirectMicrophone

    language = app.get("language", DEFAULT_LANGUAGE)
    persistent = app["persistent_marks"]
    microphone_key = app.get("microphone", MICROPHONE) if audio else None
    cached = audio.initial_microphone() if microphone_key else ((), None)
    choices, microphone = cached or ((), None)
    panel_options = {}
    if not app["preflight"] and application.platform == "windows":
        panel_options["direct_game"] = local.game_mode
    preferences = None
    warmed = False

    async def preflight(endpoint, *, warm):
        nonlocal warmed
        catalog = await channels.inspect(endpoint, warm=warm)
        if not warmed:
            await devices.probe()  # Synthetic encoder input only.
            warmed = True
        return catalog

    if app["preflight"]:
        preferences = ProfileSettings(
            preflight, app.get("preferences_path"), language,
            visible=application.visible, admission=admission,
            configured_game=bool(admission and admission.policy.configured_game),
            directory=channels.models if models == {None: None} else None,
            addresses=addresses, deployments={k: v for k, v in models.items() if k is not None},
            deployment=app.get("deployment"), platform=application.platform,
            target_labels=devices.labels, layout=devices.layout,
            local=local, desktop=devices.full_desktop, devices=choices, microphone=microphone, loop=loop,
            list_devices=audio.microphones if microphone_key else None,
            microphone_key=microphone_key)
        if prefer_language:
            # Apply once, after restoring saved choices. Only a UI edit should persist it.
            preferences.language = language
        if prefer_config and None in addresses:
            if preferences.locations[None] != addresses[None][0]:
                preferences.requested_model = None
            preferences.locations[None] = addresses[None][0]
        language = preferences.language
    elif cached is None:
        panel_options["direct_audio"] = DirectMicrophone(audio.microphones, microphone_key, start)
    try:
        application.run_panel(
            partial(start, microphone=microphone), target_name=devices.labels[language == "en"],
            peer_name=app.get("peer_label", "skydivelight"), expected_model=app.get("expected_model"),
            microphone_name=microphone.name if microphone else None, language=language,
            allow_overlay=app["allow_overlay"], overlay_target=devices.target,
            settings=preferences, persistent_marks=persistent, **panel_options)
    finally:
        if preferences:
            preferences.cancel_probe()


def run_application(application, encoder, app, *, models, addresses, policy, local,
                    open_channel, direct_connect, prefer_config, prefer_language=False):
    """Own the GUI lifetime. Pass only local settings, model pins and connection factories."""
    from client.app import SessionView, callbacks_for, desktop_worker
    from client.app._microphones import confirm_devices
    from client.session import device as session

    # Compile domain limits before any panel, probe or grant. They survive route switches.
    settings = application.settings.from_local(app)
    budgets = settings.resolve()
    target = configured_target(app)
    persistent = app["persistent_marks"]
    caps = application.capabilities
    if caps and ("local_stop" not in caps.features or target not in caps.targets):
        raise PermissionError("capture target or local stop unavailable")
    devices = application.devices(app.copy(), encoder)
    if caps and devices.full_desktop != (target == "desktop"):
        raise ValueError("device and selected target disagree")
    identity = TargetIdentity(devices.scope) if caps else None
    admission = LocalAdmission(caps, policy, identity, target, persistent) if caps else None
    audio = microphone_port(devices, requested=bool(app.get("microphone")))

    channels = SelectedConnection(open_channel)

    async def start(grant, view, *, microphone):
        selection = view.selection
        if app["preflight"] and selection is None:
            raise PermissionError("missing checked session selection")
        selected = selection.selected if selection else None
        controls = selection.local if selection else local
        if selection is None and isinstance(view, SessionView) and view.direct_game_mode is not None:
            from dataclasses import replace
            controls = replace(local, game_mode=view.direct_game_mode)
        route = selection.endpoint[0] if selection else None
        expected = models[route]
        catalog = selection.catalog if selection else None
        session.check_model(expected, selected, catalog)
        if selection and (direct_connect is None or channels.active):
            opener = partial(channels.connect, selection.endpoint)
        else:
            opener = direct_connect
        device = selection.microphone if selection else microphone
        if grant.audio:
            if audio is None:
                raise PermissionError("no authorized local microphone")
            wait = view.wait_for_discovery if isinstance(view, SessionView) else None
            current = await confirm_devices(audio.microphones, wait)
            if wait and (current is None or view.snapshot().stopping):
                return
            check_microphone(device, current)
        device_options = policy.select(controls.action_protocol, local=controls)
        callbacks = callbacks_for(grant, view)
        confirmed = None
        if grant.video and target is not None:
            profile = DesktopProfile(device_options.platform, target, controls.action_protocol,
                                     device_options.timeline, extra_keys=device_options.extra_keys)
            # A local window can move between confirmation and opening. Its native
            # identity remains bound by the device adapter, never by coordinates.
            confirmed = (session.confirmed_target(profile, selection.layout)
                         if selection and target != "window" else profile)
        transport = controls.transport if selection and devices.full_desktop else "source"
        plan = budgets.for_grant(grant, device_options, settings, manual_priority=controls.manual_priority,
                                 persistent_marks=persistent, transport=transport)
        if identity:
            identity.check()
        backend = devices.backend(grant, controls, selection, device)
        if not all(callable(getattr(backend, name, None)) for name in ("describe", "layout", "open")):
            raise TypeError("device factory must return a DesktopBackend")
        return await session.run_plan(grant, backend, plan, opener=opener, callbacks=callbacks,
                                      preferences=selected, catalog=catalog, confirmed_target=confirmed,
                                      identity=identity, capabilities=caps)

    with desktop_worker() as loop:
        failure = None
        try:
            _show_application(application, devices, app, start, loop=loop, local=local, models=models,
                             addresses=addresses, prefer_config=prefer_config, channels=channels, audio=audio,
                             admission=admission, prefer_language=prefer_language)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if channels.active:
                with cleanup_step(failure, "preflight cleanup"):
                    asyncio.run_coroutine_threadsafe(channels.close(), loop).result()
