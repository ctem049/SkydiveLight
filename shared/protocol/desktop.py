"""Per-authorization declaration for the H.264 / Opus desktop profile."""
from dataclasses import dataclass, field
from typing import Literal, get_args

from shared.actions.dialects import DIALECTS, SHORT_JS, dialect
from shared.actions.keys import check_holds, check_extra_keys
from ..events import Grant
from .failures import HandshakeRejected, Rejection
from .geometry import Geometry
from .preferences import Catalog, Preferences


Platform = Literal["windows", "macos", "linux"]
PLATFORMS = get_args(Platform)


@dataclass(frozen=True, slots=True)
class DesktopSupport:
    """Capabilities advertised by a peer, independent of device permissions."""
    platforms: tuple[str, ...]
    action_protocols: tuple[str, ...]

    def __post_init__(self):
        for names, known in ((self.platforms, PLATFORMS), (self.action_protocols, DIALECTS)):
            if (type(names) is not tuple or any(type(n) is not str or n not in known for n in names)
                    or len(names) != len(set(names))):
                raise ValueError("invalid desktop allowlist")

    def accepts(self, platform, protocol):
        return platform in self.platforms and protocol in self.action_protocols


@dataclass(frozen=True, slots=True)
class DesktopCatalog(Catalog):
    """Preference limits and device capabilities for desktop preflight."""
    support: DesktopSupport

    def __post_init__(self):
        Catalog.__post_init__(self)
        if not isinstance(self.support, DesktopSupport):
            raise ValueError("missing desktop capabilities")


def selection_error(catalog: Catalog, platform: str, protocol: str):
    if not isinstance(catalog, DesktopCatalog) or platform not in catalog.support.platforms:
        return Rejection.PLATFORM
    if protocol not in catalog.support.action_protocols:
        return Rejection.ACTIONS
    return None


@dataclass(frozen=True, slots=True)
class DesktopProfile:
    """Device identity and protocol support. Neither is an authorization."""
    platform: Platform
    target: Literal["desktop", "display", "window"]
    dialect: str = SHORT_JS.name
    timeline: bool = False
    extra_keys: tuple[str, ...] = field(default=(), kw_only=True, metadata={"omit_default": True})

    def __post_init__(self):
        if self.platform not in PLATFORMS or self.target not in (
                "desktop", "display", "window"):
            raise ValueError("unknown desktop profile")
        dialect(self.dialect).check_timing(self.timeline)
        check_extra_keys(self.extra_keys)

    @classmethod
    def for_device(cls, platform, target, protocol, *, timeline):
        return cls(platform, target, SHORT_JS.name if protocol is None else protocol, timeline)

    @property
    def primary_modifier(self):
        return "cmd" if self.platform == "macos" else "ctrl"


WINDOWS = DesktopProfile("windows", "desktop")


@dataclass(frozen=True, slots=True)
class DesktopOffer:
    grant: Grant
    monitors: tuple[tuple[int, int, int, int], ...]
    timed_keys: bool
    input_ownership: bool
    key_holds: bool
    mouse_holds: bool
    type_paste: bool
    manual_priority: bool
    persistent_marks: bool
    voice_receipts: bool
    profile: DesktopProfile = field(default=WINDOWS, kw_only=True)
    preferences: Preferences | None = None
    transport: Literal["source", "canvas"] = "source"
    clear_queue: bool = field(default=False, kw_only=True, metadata={"omit_default": True})

    @property
    def device_profile(self):
        return self.profile

    def check_catalog(self, catalog: Catalog):
        """Offline check before opening devices. The server rechecks at grant time."""
        profile = self.device_profile
        if reason := selection_error(catalog, profile.platform, profile.dialect):
            raise HandshakeRejected(reason)
        if self.grant.input and not catalog.input or self.grant.overlay and not catalog.overlay:
            raise HandshakeRejected(Rejection.DENIED)
        if self.grant.audio and not catalog.audio:
            raise HandshakeRejected(Rejection.AUDIO)
        if self.grant.input and (not catalog.defaults.stream_type
                                 or self.preferences and not self.preferences.stream_type):
            raise HandshakeRejected(Rejection.ACTIONS)
        try:
            prefs = catalog.check(self.preferences or catalog.defaults)
        except PermissionError as exc:
            raise HandshakeRejected(Rejection.SETTINGS) from exc
        if self.grant.video:
            try:
                Geometry(self.monitors, prefs.scale)
            except ValueError as exc:
                raise HandshakeRejected(Rejection.GEOMETRY) from exc

    def __post_init__(self):
        if self.preferences is not None and not isinstance(self.preferences, Preferences):
            raise ValueError("invalid preferences")
        if not isinstance(self.grant, Grant) or type(self.monitors) is not tuple:
            raise ValueError("missing grant or geometry")
        if self.transport not in ("source", "canvas") or (
                self.transport == "canvas" and (not self.grant.video or not self.preferences)):
            raise ValueError("canvas requires a negotiated video scale")
        if any(type(flag) is not bool for flag in (
                self.grant.video, self.grant.input, self.grant.overlay, self.grant.audio,
                self.key_holds, self.mouse_holds, self.timed_keys, self.type_paste,
                self.input_ownership, self.manual_priority, self.persistent_marks, self.voice_receipts,
                self.clear_queue)):
            raise ValueError("capabilities must be explicit booleans")
        if self.grant.video != bool(self.monitors) or self.grant.input and not self.grant.video:
            raise ValueError("unauthorized target")
        check_holds(self.timed_keys, self.input_ownership, self.key_holds, self.mouse_holds)
        if self.persistent_marks and not self.grant.overlay or self.voice_receipts and not self.grant.audio:
            raise ValueError("feedback was not authorized")

        if not isinstance(self.profile, DesktopProfile):
            raise ValueError("invalid profile")
        if self.profile.target != "desktop" and len(self.monitors) > 1:
            raise ValueError("single target cannot span multiple capture rectangles")
        if self.profile.timeline and not (self.timed_keys and self.input_ownership):
            raise ValueError("timeline requires timed keys and input ownership")
