"""Native macOS devices for a single locally selected, immutable capture scope."""
from dataclasses import dataclass, field, replace
from functools import partial
from secrets import randbits

from client.defaults import SHOW_CURSOR
from client.media.av import AvEncoder
from client.platform.capabilities import SCREEN_CAPTURE_KIT as CAPABILITIES
from client.platform.native import native_desktop
from client.platform.target import TargetIdentity
from client.session.device import run_device
from client.session.options import DEFAULT_CHOICES, SessionCallbacks, SessionSettings
from shared.protocol.desktop import DesktopProfile
from .bridge import Controls, microphones, native
from .capture import Capture
from .geometry import FrameMaps, Target
from .input import MacDevice


def check_access(grant, target, manual):
    """Read current permissions without prompting from a background thread."""
    import Quartz as q
    if not q.CGPreflightScreenCaptureAccess():
        raise PermissionError("screen recording unavailable")
    if grant.input and (not q.CGPreflightPostEventAccess()
                        or manual and not q.CGPreflightListenEventAccess()
                        or target.requires_focus and not native().skydivelight_accessibility(0)):
        raise PermissionError("input or focus verification unavailable")


@dataclass(frozen=True)
class MacBackend:
    target: Target
    protocol: str
    encoder: AvEncoder = AvEncoder()
    microphone: tuple[str, str] | None = None
    cursor: bool = SHOW_CURSOR
    registered: object = None
    mapping: FrameMaps | None = None
    identity: TargetIdentity = field(init=False)

    def __post_init__(self):
        if self.mapping is None:
            object.__setattr__(self, "mapping", FrameMaps(self.target))
        elif self.mapping.target != self.target:
            raise ValueError("capture mapping belongs to another selection")
        object.__setattr__(self, "identity", TargetIdentity(self.mapping.scope))

    def capabilities(self):
        features = CAPABILITIES.features
        if self.target.kind == "window":
            features = features - {"canvas"}
        return replace(CAPABILITIES, targets=frozenset({self.target.kind}), features=features)

    def describe(self, options):
        if options.platform != "macos" or options.extra_keys:
            raise ValueError("macOS device with a supported keyboard mapping required")
        return DesktopProfile.for_device("macos", self.target.kind, self.protocol, timeline=options.timeline)

    def layout(self):
        return self.mapping.layout

    def _validate(self, grant, manual):
        self.identity.check()
        try:
            self.target.validate()
            check_access(grant, self.target, manual)
        except Exception:
            self.mapping.invalidate()
            raise

    def open(self, offer, options, limits):
        grant = offer.grant
        self.capabilities().validate(offer, game_mode=options.game_mode)
        if (not grant.video or offer.device_profile != self.describe(options)
                or self.layout() != offer.monitors or grant.audio != bool(self.microphone)):
            raise PermissionError("authorization no longer matches local selection")
        if grant.audio and (not native().skydivelight_audio_permission(0)
                            or microphones().count(self.microphone) != 1):
            raise PermissionError("microphone no longer available")
        manual = grant.input and offer.manual_priority
        validate = partial(self._validate, grant, manual)
        validate()
        marker = randbits(62) | 1
        return native_desktop(
            offer, options, limits, encoder=self.encoder, input_domain="quartz",
            capture=lambda fps: Capture(grant, self.target, fps, self.microphone[0] if grant.audio else None,
                                        self.cursor, frames=self.mapping),
            controls=partial(Controls, manual=manual, marker=marker, registered=self.registered,
                             validate=validate),
            device=MacDevice(self.target, marker, allow_paste=grant.input and options.type_paste),
            maps_for=self.mapping.maps_for)


async def run_macos(grant, backend, *, opener, options, view, settings, preferences, bind_local,
                    catalog=None, callbacks=None):
    """Embedding entry point. The same shared session owns preflight checks and cleanup."""
    transport = "source" if backend.target.kind == "window" else settings.get("transport", DEFAULT_CHOICES.transport)
    return await run_device(
        grant, backend, options=options, opener=opener, preferences=preferences, transport=transport,
        settings=SessionSettings.from_local(settings), catalog=catalog, identity=backend.identity,
        confirmed_target=(backend.describe(options), backend.layout()),
        manual_priority=settings.get("manual_priority", DEFAULT_CHOICES.manual_priority), wait_for_asr=grant.audio,
        persistent_marks=grant.overlay and settings.get("persistent_marks", DEFAULT_CHOICES.persistent_marks),
        callbacks=callbacks or SessionCallbacks(
            show=view.show if grant.overlay else None,
            bind_annotations=view.bind_annotations if grant.overlay else None,
            speech_ack=view.speech_ack if grant.audio else None,
            bind_local=bind_local, status=view.update))
