"""Local facts only. Device names, portal tokens and native handles never go on the wire."""
from dataclasses import dataclass
from types import MappingProxyType

from shared.actions.keys import check_extra_keys
from shared.protocol.desktop import DesktopOffer, PLATFORMS

from ..input.contract import BUILTIN_INPUT, OFFER_FLAGS

_BASE = frozenset({"audio", "input", "local_stop", "canvas"})
_INTERACTIVE = _BASE | {"overlay", "manual_priority", "persistent_marks"}
_FEATURES = _INTERACTIVE.union(*BUILTIN_INPUT.values())


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Snapshot of the selected local backend after user consent, before open."""
    platform: str
    backend: str
    targets: frozenset[str]
    features: frozenset[str]
    extra_keys: tuple[str, ...] = ()

    def __post_init__(self):
        if (self.platform not in PLATFORMS or type(self.backend) is not str or not self.backend.strip()
                or type(self.targets) is not frozenset or not self.targets <= {"desktop", "display", "window"}
                or type(self.features) is not frozenset or not self.features <= _FEATURES):
            raise ValueError("invalid backend capabilities")
        check_extra_keys(self.extra_keys)

    def input_gaps(self, options, *, manual_priority, timeline, game_mode, extra_keys):
        """The same capability calculation before consent and against the final wire offer."""
        required = {"input"}
        required.update(k for k in OFFER_FLAGS if getattr(options, k))
        if manual_priority:
            required.add("manual_priority")
        if timeline:
            required.add("timeline")
        if game_mode:
            required.add("game_mode")
        missing = required - self.features
        if not set(extra_keys) <= set(self.extra_keys):
            missing.add("keyboard layout")
        return frozenset(missing)

    def validate(self, offer: DesktopOffer, *, game_mode=False):
        profile, grant = offer.device_profile, offer.grant
        if profile.platform != self.platform or grant.video and profile.target not in self.targets:
            raise PermissionError("unsupported capture target or platform")
        required = {"local_stop"}
        required.update(name for name in ("audio", "input", "overlay") if getattr(grant, name))
        if grant.input:
            if offer.clear_queue:
                required.add("clear_queue")
            required.update(self.input_gaps(offer, manual_priority=offer.manual_priority,
                                            timeline=profile.timeline, game_mode=game_mode,
                                            extra_keys=profile.extra_keys))
        if offer.persistent_marks:
            required.add("persistent_marks")
        if offer.transport == "canvas":
            required.add("canvas")
        if missing := required - self.features:
            raise PermissionError("missing local capabilities: " + ", ".join(sorted(missing)))

# Static upper bounds used by the configuration reader and the native adapters.
# The selected target and local grant can narrow them further.
_TARGETS = frozenset({"desktop", "display", "window"})
WIN32 = BackendCapabilities("windows", "win32", _TARGETS, _INTERACTIVE | BUILTIN_INPUT["windows"])
SCREEN_CAPTURE_KIT = BackendCapabilities("macos", "screen-capture-kit", _TARGETS,
                                         _INTERACTIVE | BUILTIN_INPUT["macos"])
X11 = BackendCapabilities("linux", "xcb", frozenset({"display"}), _BASE | BUILTIN_INPUT["linux"])
BUILTIN_CAPABILITIES = MappingProxyType({c.platform: c for c in (WIN32, SCREEN_CAPTURE_KIT, X11)})
