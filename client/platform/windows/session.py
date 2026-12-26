"""Assembly for an already authorized Windows target and an authenticated connection."""
from dataclasses import dataclass, fields, replace
from functools import partial
from threading import Event

from shared.events import Grant
from shared.protocol.desktop import DesktopProfile

from ...input import InputLimits, InputOptions
from ...media.av import AvEncoder
from ...session.device import run_device
from ...session.options import SessionCallbacks, SessionPolicy, SessionSettings
from ..capabilities import WIN32
from ..native import native_desktop
from .capture import (FullDesktop, Monitor, Target, Window, WindowsCapture, current_rect,
                      monitor_rects, validate_capture_bounds)
from . import DEFAULT_MAPPING, PASTE_READ_MS
from .controls import WindowsControls
from .input import WindowsDevice
from .pacing import precision_waiter


@dataclass(frozen=True, kw_only=True)
class WindowsHardware:
    action_protocol: str | None = None
    confirmed_layout: tuple | None = None
    mapping: str = DEFAULT_MAPPING
    paste_read_ms: int = PASTE_READ_MS


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowsSettings(SessionSettings, WindowsHardware):
    """The flat run_windows API joins the two schemas only at this boundary."""

    def hardware(self):
        return WindowsHardware(**{f.name: getattr(self, f.name) for f in fields(WindowsHardware)})


@dataclass(frozen=True, slots=True)
class WindowsBackend:
    """A target chosen locally. Re-read geometry when opening each new grant."""
    target: Target | None
    settings: WindowsHardware = WindowsHardware()
    encoder: AvEncoder = AvEncoder()
    dll: str | None = None
    endpoint_id: str | None = None
    overlay_hwnd: int | None = None

    def capabilities(self):
        if isinstance(self.target, FullDesktop):
            return WIN32
        return replace(WIN32, features=WIN32.features - {"canvas"})

    def layout(self):
        if self.target is None:
            return ()
        desktop = isinstance(self.target, FullDesktop)
        if not desktop and not isinstance(self.target, (Window, Monitor)):
            raise ValueError("unsupported capture target")
        bounds = monitor_rects() if desktop else (current_rect(self.target),)
        validate_capture_bounds(bounds, full_desktop=desktop)
        return bounds

    def describe(self, options):
        if options.extra_keys:
            raise ValueError("extra layout keys require a device with an explicit mapping")
        if options.platform != "windows":
            raise ValueError("Windows device required")
        kind = "window" if isinstance(self.target, Window) else (
            "display" if isinstance(self.target, Monitor) else "desktop")
        return DesktopProfile.for_device(options.platform, kind, self.settings.action_protocol, timeline=options.timeline)

    def open(self, offer, options, limits):
        settings, encoder = self.settings, self.encoder
        dll, endpoint_id = self.dll, self.endpoint_id
        target, grant = self.target, offer.grant
        if grant.video != (target is not None) or (endpoint_id is not None and not grant.audio):
            raise PermissionError("target or audio was not authorized")
        if (settings.confirmed_layout is not None and not isinstance(target, Window)
                and settings.confirmed_layout != offer.monitors):
            raise PermissionError("display layout changed since confirmation")
        if offer.device_profile != self.describe(options):
            raise PermissionError("capture profile differs from the authorized offer")
        if offer.transport == "canvas" and not isinstance(target, FullDesktop):
            raise ValueError("canvas requires full desktop")
        refresh = Event() if grant.input else None
        device = WindowsDevice(refresh_keyboard=refresh,
                               hwnd=target.hwnd if isinstance(target, Window) else None,
                               monitor=offer.monitors[0] if isinstance(target, Monitor) else None,
                               mapping=settings.mapping, paste_read_ms=settings.paste_read_ms)
        controls = partial(WindowsControls, manual_priority=offer.manual_priority)
        if grant.input:
            controls = partial(controls, on_injected=device.observe_injected, refresh_keyboard=refresh)
        return native_desktop(
            offer, options, limits, encoder=encoder, device=device, controls=controls,
            capture=lambda fps: WindowsCapture(target, fps=fps, dll=dll, endpoint_id=endpoint_id,
                                                overlay_hwnd=self.overlay_hwnd if grant.overlay else None),
            precision_waiter=precision_waiter)


async def run_windows(grant: Grant, target: Target | None, *, opener, options: InputOptions,
                      settings: WindowsSettings = WindowsSettings(), encoder: AvEncoder = AvEncoder(),
                      dll=None, endpoint_id: str | None = None, preferences=None,
                      catalog=None, limits: InputLimits | None = None,
                      policy: SessionPolicy | None = None,
                      show=None, speech_ack=None, bind_local=None, bind_annotations=None, status=None, **overrides):
    """Local application entry. The opener must verify the peer and negotiate this grant.

    No UI, automatic target selection, microphone permission or service discovery here.
    Use a new grant and a new call for any reconnect or display configuration change.
    """
    if overrides:
        settings = replace(settings, **overrides)
    callbacks = SessionCallbacks(show=show, speech_ack=speech_ack, bind_local=bind_local,
                                 bind_annotations=bind_annotations, status=status)
    if grant.video != (target is not None):
        raise ValueError("select exactly the authorized capture target")
    if endpoint_id is not None and not grant.audio:
        raise PermissionError("microphone endpoint requires an audio grant")
    backend = WindowsBackend(target, settings.hardware(), encoder, dll, endpoint_id)
    return await run_device(grant, backend, opener=opener, options=options, settings=settings,
                            callbacks=callbacks, preferences=preferences, catalog=catalog,
                            limits=limits, policy=policy)
