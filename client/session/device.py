"""One assembly and cleanup path for all locally authorized platforms."""
import asyncio
from dataclasses import replace

from shared.events import Grant
from shared.protocol.desktop import DesktopProfile, WINDOWS

from ..diagnostics import cleanup_step
from ..input import InputLimits, InputOptions
from ..platform import BackendCapabilities, DesktopBackend
from .live import LiveSession
from .offer import desktop_offer
from .options import SessionCallbacks, SessionPlan, SessionPolicy, SessionSettings


def check_model(expected, preferences, catalog=None):
    """A checked selection must agree with both the local pin and the probed route."""
    actual = preferences.model if preferences is not None else None
    if ((expected is not None and actual != expected)
            or (catalog is not None and actual != catalog.defaults.model)):
        raise PermissionError("different deployment model")


def confirmed_target(profile, layout):
    """Never downgrade a confirmed display to a profile-only identity check."""
    if not layout:
        raise PermissionError("missing confirmed desktop layout")
    return profile, layout


def prepare_offer(grant, backend, options, settings, callbacks, preferences, catalog, confirmed_target):
    """Resolve negotiated and physical constraints without opening a device."""
    manual_priority, audio_enabled = settings.manual_priority, settings.audio_enabled
    if (any(type(v) is not bool for v in (grant.video, grant.input, grant.audio, grant.overlay,
                                           manual_priority, audio_enabled, settings.wait_for_asr,
                                           settings.persistent_marks))
            or grant.input and not grant.video or grant.overlay and callbacks.show is None):
        raise ValueError("incomplete or invalid local authorization")
    if not isinstance(options, InputOptions):
        raise ValueError("input capabilities must be negotiated")
    if grant.input and preferences is not None and not preferences.stream_type:
        raise PermissionError("desktop input requires streaming type")
    profile = backend.describe(options)
    offer = desktop_offer(grant, backend.layout(), options, manual_priority=manual_priority,
                          profile=None if profile == WINDOWS else profile,
                          persistent_marks=settings.persistent_marks, voice_receipts=callbacks.speech_ack is not None,
                          preferences=preferences, transport=settings.transport)
    if confirmed_target is not None:
        if isinstance(confirmed_target, DesktopProfile):
            if confirmed_target != offer.device_profile:
                raise PermissionError("desktop profile changed since local authorization")
        elif confirmed_target != (offer.device_profile, offer.monitors):
            raise PermissionError("desktop profile or layout changed since local authorization")
    if catalog is not None:
        offer.check_catalog(catalog)
    if not callable(getattr(backend, "capabilities", None)):
        raise TypeError("devices must declare local capabilities")
    capabilities = backend.capabilities()
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("expected immutable backend capabilities")
    if grant.input and "clear_queue" in capabilities.features:
        offer = replace(offer, clear_queue=True)
    capabilities.validate(offer, game_mode=options.game_mode)
    return offer


async def run_device(grant: Grant, backend: DesktopBackend, *, options: InputOptions, opener,
                     settings: SessionSettings = SessionSettings(), limits: InputLimits | None = None,
                     policy: SessionPolicy | None = None, callbacks: SessionCallbacks = SessionCallbacks(),
                     preferences=None, catalog=None, confirmed_target=None, identity=None, **overrides):
    """One entry for GUI and unattended devices. Validate before allocating native handles."""
    plan = settings.bind(options, limits=limits, policy=policy, **overrides)
    return await run_plan(grant, backend, plan, opener=opener, callbacks=callbacks,
                          preferences=preferences, catalog=catalog, confirmed_target=confirmed_target, identity=identity)


async def run_plan(grant: Grant, backend: DesktopBackend, plan: SessionPlan, *, opener,
                   callbacks: SessionCallbacks, preferences, catalog, confirmed_target,
                   identity=None, capabilities=None):
    """Single execution boundary. Only negotiated device facts are resolved here."""
    options, limits, policy = plan.options, plan.limits, plan.policy
    offer = prepare_offer(grant, backend, options, plan, callbacks, preferences,
                          catalog, confirmed_target)
    if capabilities is not None:
        capabilities.validate(offer, game_mode=options.game_mode)
    if identity is not None:
        identity.check()
    desktop = backend.open(offer, options, limits)
    failure = None
    try:
        try:
            if identity is not None:
                identity.check()
                if desktop.check_target is not None:
                    raise ValueError("only one target identity owner is allowed")
                desktop = replace(desktop, check_target=identity.check)
            session = LiveSession(grant, desktop, offer.monitors, opener=lambda _: opener(offer),
                                  callbacks=callbacks, policy=policy, audio_enabled=plan.audio_enabled,
                                  wait_for_asr=plan.wait_for_asr)
        except BaseException as setup:
            # The session never took ownership. Preserve the cause even if both closers fail.
            with cleanup_step(setup, "capture stop"):
                desktop.capture.stop()
            with cleanup_step(setup, "input cleanup"):
                await desktop.input.aclose()
            raise
        link = await session.connect(grant)
        await session.run(grant, link)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if desktop.join:
            with cleanup_step(failure, "capture teardown", timeout_detail="native capture did not exit"):
                if not await asyncio.to_thread(desktop.join, policy.capture_join_timeout):
                    raise TimeoutError("native capture did not exit")
    return session.status
