"""Readiness and local preferences. A saved selection never grants access by itself."""
from dataclasses import dataclass, field, fields, replace
from functools import partial

from shared.actions.dialects import SHORT_JS
from shared.protocol.desktop import DesktopCatalog, WINDOWS, selection_error
from shared.protocol.failures import Rejection
from shared.protocol.geometry import Geometry, valid_scales
from shared.protocol.preferences import LANGUAGES, MODELS, SCALES, Preferences, valid_model_id

from client.defaults import WARM_CHECK
from client.input.contract import DEFAULT_INPUT
from client.session.options import DEFAULT_CHOICES, selected_microphone

from ._preflight import Preflight
from ._store import ProfileStore, restore_choices


@dataclass(frozen=True, slots=True)
class LocalOptions:
    manual_priority: bool = DEFAULT_CHOICES.manual_priority
    type_paste: bool = DEFAULT_INPUT.type_paste
    warm_check: bool = WARM_CHECK
    transport: str = DEFAULT_CHOICES.transport
    game_mode: bool = DEFAULT_INPUT.game_mode
    cross_screen_marks: bool = False
    action_protocol: str = SHORT_JS.name

    @classmethod
    def from_local(cls, app, options):
        """Read device settings and apply explicit local preferences."""
        # [input] owns the input capabilities.
        keys = (f.name for f in fields(cls) if f.name not in {"game_mode", "type_paste"})
        return cls(game_mode=options.game_mode, type_paste=options.type_paste,
                   **{key: app[key] for key in keys if key in app})

    def __post_init__(self):
        if (self.transport not in ("source", "canvas")
                or type(self.action_protocol) is not str or self.action_protocol != SHORT_JS.name
                or any(type(v) is not bool for v in
                       (self.manual_priority, self.type_paste, self.warm_check,
                        self.game_mode, self.cross_screen_marks))):
            raise ValueError("invalid local settings")


@dataclass(frozen=True, slots=True)
class SessionSelection:
    """The checked UI choices for one launch. This snapshot never grants device access."""
    endpoint: tuple
    catalog: DesktopCatalog
    selected: Preferences
    local: LocalOptions
    microphone: object | None
    layout: tuple | None
    # Created after consent. Local only, never part of saved options or the offer.
    overlay_handle: int | None = field(default=None, repr=False, compare=False)


class ProfileSettings:
    """Only the UI thread reads or changes the selected immutable settings."""

    def __init__(self, inspect, path, language, *, target_labels=None, layout=None,
                 local=None, desktop=True, devices=(), microphone=None, loop=None,
                 list_devices=None, microphone_key=None, deployments=None, deployment=None,
                 platform=WINDOWS.platform, addresses=None,
                 admission=None, directory=None, configured_game=False, visible=None):
        self.directory = directory
        self.models = ()
        self.requested_model = None
        self.admission = admission
        self.deployments = dict(deployments or {})
        if (self.deployments and deployment not in self.deployments
                or not self.deployments and deployment is not None
                or any(not valid_model_id(model) for model in self.deployments.values())):
            raise ValueError("unknown deployment")
        self.deployment, self.platform = deployment, platform
        self.layout = layout
        self.scales = SCALES
        self.scale_preview = ""
        self._monitors = None
        self.scale_changed = False
        self.target_labels = target_labels
        self._inspect = inspect
        self.store = ProfileStore(path)
        self.visible = visible
        self.addresses = addresses or {}
        self.locations = {name: self.store.read_address(*address)
                          for name, address in self.addresses.items()}
        if self.directory and None in self.addresses:
            self.requested_model = self.store.read_route_model(self.addresses[None][1], self.locations[None])
        self.loop = loop
        self.desktop = desktop
        self.devices, self.microphone = tuple(devices), microphone
        self.list_devices = list_devices
        self.microphone_key = microphone_key
        if local is None:
            from client.application import local_options
            local = local_options(platform)()
        self.local, self.language = self.store.read_local(
            local, language, visible=visible, configured_game=configured_game)
        self._overrides = {}
        self.selected = self.catalog = None
        self.failed = self.unsaved = False
        self.failure = None
        self.preflight = Preflight(loop)

    @property
    def checked_layout(self):
        return self._monitors if self.catalog else None

    @property
    def endpoint(self):
        name = self.deployment
        base = (name, self.locations.get(name))
        return (*base, self.requested_model) if self.requested_model else base

    def choose_model(self, model):
        if model not in self.models:
            raise ValueError("unknown model")
        if None in self.addresses:
            try:
                self.store.save_route_model(self.addresses[None][1], self.locations[None], model)
            except OSError:
                self.unsaved = True
        self.requested_model = model
        self._reset_selection()

    def set_address(self, text):
        """Apply an explicit local edit. Never mutate a running or prechecked channel."""
        name = self.deployment
        default, scope = self.addresses[name]
        location = default if text is None else default.parse(text, allow_tls_url=False)
        self.store.save_address(default, scope, location)
        self.locations[name] = location
        self.models, self.requested_model = (), None
        self._reset_selection()

    @property
    def inspect(self):
        """Bind the destination on the UI thread, before any worker is scheduled."""
        if self._inspect is not None:
            return partial(self._inspect, self.endpoint, warm=self.local.warm_check)

    @property
    def pending(self):
        return self.preflight.pending

    @property
    def warm(self):
        return self.local.warm_check and self.catalog is not None and self.preflight.fresh

    def refresh_devices(self):
        """Refresh before consent. An explicit endpoint never follows a new default."""
        if self.list_devices is None:
            return False
        return self.apply_devices(tuple(self.list_devices()))

    def apply_devices(self, devices):
        """Resolve the current preference only on the UI thread."""
        selected = selected_microphone(devices, self.microphone_key)
        changed = (devices, selected) != (self.devices, self.microphone)
        self.devices, self.microphone = devices, selected
        return changed

    def poll(self):
        reply = self.preflight.poll(self.inspect)
        if reply is None:
            return False
        self.failure = reply.failure
        if self.directory:
            available = tuple(name for name in self.directory(self.endpoint) if name in MODELS)
            if available:
                self.models = available
        if reply.catalog is None:
            self.catalog = None
        else:
            try:
                if self.requested_model and reply.catalog.defaults.model != self.requested_model:
                    raise PermissionError("model changed")
                monitors = self.layout() if self.layout else None
                if self.catalog != reply.catalog or monitors != self._monitors:
                    self._apply(reply.catalog, keep_current=True, monitors=monitors)
            except (OSError, ValueError) as error:
                self.catalog = None
                self.failure = "desktop.profile" if isinstance(error, PermissionError) else "TargetUnavailable"
                self.preflight.rejected_locally()
        self.failed = self.catalog is None
        return True

    def refresh(self):
        self.preflight.refresh()
        self.catalog = None

    def switch(self, name):
        """Discard stale readiness and selection. Local device preferences survive."""
        if name not in self.deployments:
            raise ValueError("unknown deployment")
        if name != self.deployment:
            self.deployment = name
            self._reset_selection()

    def _reset_selection(self):
        self.cancel_probe()
        self.selected, self.failure, self.failed = None, None, False

    def cancel_probe(self):
        self.preflight.cancel()
        self.catalog = None

    @property
    def incompatible(self):
        if self.catalog is None:
            return None
        reason = selection_error(self.catalog, self.platform, self.local.action_protocol)
        return {Rejection.PLATFORM: "platform", Rejection.ACTIONS: "protocol"}.get(reason)

    def unavailable(self, *, input=False, audio=False, overlay=False):
        """Explain the requested grant before consent. Never change saved choices."""
        missing = set()
        catalog = self.catalog
        for name, requested in (("input", input), ("audio", audio), ("overlay", overlay)):
            if requested and (not catalog or not getattr(catalog, name)):
                missing.add(name)
        if self.admission:
            missing.update(self.admission.gaps(self.local, input=input, overlay=overlay))
        return frozenset(missing)

    def check_selection(self):
        if (self.catalog is None or self.incompatible or
                self.deployment and self.catalog.defaults.model != self.deployments[self.deployment]):
            raise PermissionError("selection not supported by this deployment")
        self.catalog.check(self.selected)

    def validate(self):
        """Check the exact local selection again immediately before a grant."""
        self.check_selection()
        if self.admission:
            self.admission.identity.check()
        layout = tuple(self.layout()) if self.layout else None
        if self.admission and self.admission.target != "window" and layout != self._monitors:
            raise ValueError("approved desktop layout changed")
        if layout is not None and self.selected.scale not in valid_scales(layout):
            raise ValueError("target changed")
        return SessionSelection(self.endpoint, self.catalog, self.selected, self.local, self.microphone, layout)

    def load(self, catalog, *, keep_current=False, monitors=None):
        self._apply(catalog, keep_current=keep_current, monitors=monitors)
        self.preflight.accepted()

    def _apply(self, catalog, *, keep_current, monitors):
        prefs = catalog.defaults
        if prefs.model not in MODELS and self.deployments.get(self.deployment) != prefs.model:
            self.catalog = None
            raise PermissionError("extension model requires an explicit local pin")
        if not (keep_current and self.selected and self.selected.model == prefs.model):
            self._overrides = self.store.read_model(prefs)
        # A temporarily locked or out-of-range choice stays in the model profile.
        edits = {k: self._overrides[k] for k in catalog.editable if k in self._overrides}
        if self.visible is not None:
            edits = {k: v for k, v in edits.items() if k in self.visible}
        if "language" in catalog.editable:
            edits["language"] = self.language
        prefs, _ = restore_choices(prefs, edits, check=catalog.check)
        if self.admission:
            features = self.admission.capabilities.features
            catalog = replace(catalog, **{name: getattr(catalog, name) and name in features
                                          for name in ("input", "overlay", "audio")})
        if catalog.input and not prefs.stream_type:
            # Do not grant control to a service that only advertises whole-text input.
            catalog = replace(catalog, input=False)
        if self.layout and monitors is None:
            monitors = self.layout()
        scales = valid_scales(monitors) if self.layout else SCALES
        self.scales = tuple(s for s in scales if s != "auto" or catalog.defaults.scale == "auto")
        self.scale_preview = ""
        if monitors and "auto" in self.scales:
            display = Geometry(monitors, "auto")
            w, h = display.viewport[2:]
            ratio = max(w, h) / max(display.bounds[2:])
            self.scale_preview = f" · {ratio:.1%} · {w}×{h}"
        self.scale_changed = prefs.scale not in self.scales
        if self.scale_changed:
            if not self.scales or "scale" not in catalog.editable:
                raise ValueError("no allowed display scale")
            prefs = replace(prefs, scale=self.scales[0])
        self.selected = prefs
        self._monitors = tuple(monitors) if monitors is not None else None
        self.catalog = catalog

    def save(self, **changes):
        if self.visible is not None and changes.keys() - self.visible:
            raise PermissionError("setting is fixed by the desktop app")
        if "stream_type" in changes:
            raise PermissionError("streaming is a service capability")
        choose_device = "microphone" in changes
        device = changes.pop("microphone", None)
        if choose_device and (device is None or device not in self.devices):
            raise ValueError("unknown device")
        local = {f.name: changes.pop(f.name) for f in fields(self.local) if f.name in changes}
        candidate = replace(self.local, **local) if local else self.local
        chose_language = "language" in changes
        language = changes.pop("language", self.language)
        if language not in LANGUAGES:
            raise ValueError("unsupported language")
        if self.catalog is None and changes:
            raise PermissionError("model settings require a verified connection")
        if "scale" in changes and changes["scale"] not in self.scales:
            raise ValueError("unsupported target size")
        if self.catalog and "language" in self.catalog.editable and language != self.language:
            changes["language"] = language
        if changes and changes.keys() - set(self.catalog.editable):
            raise PermissionError("setting is locked by the deployment")
        selected = self.catalog.check(replace(self.selected, **changes)) if changes else self.selected
        if choose_device:
            self.microphone_key = device.endpoint_id
            self.microphone = device
            if not changes and not local and language == self.language:
                return
        if changes:
            self.selected = selected
            if "scale" in changes:
                self.scale_changed = False
        self.local, self.language = candidate, language
        self.unsaved = False
        try:
            if chose_language:
                local["language"] = language
            self.store.save_choices(local, self.selected, self._overrides, changes)
        except OSError:
            self.unsaved = True


def speech_choices(label):
    return {label("跟随会话语言", "Follow session language"): None, "中文": "zh", "English": "en"}


def threshold_choices(catalog, label):
    default, *others = catalog.thresholds
    def display(n):
        return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"

    choices = {label("默认", "Default") + f" ({display(default)})": None}
    choices.update({display(n): n for n in sorted(others + [default])})
    return choices
