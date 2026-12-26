"""Shared assembly for native BGRA and PCM sources. Capture starts only after connect."""
from collections.abc import Callable

from shared.events import FrameRef
from shared.protocol.desktop import DesktopOffer

from ..capture import BgraFrame, Capture, audio_source
from ..diagnostics import cleanup_step
from ..input import AuthorizedDevice, InputExecutor, InputLimits, InputOptions
from ..input.contract import OFFER_FLAGS, Binding
from ..input.geometry import DisplayMap, MappedBinding
from ..media.av import AvEncoder, SessionEncoder
from . import Controls, Desktop


def native_desktop(offer: DesktopOffer, options: InputOptions, limits: InputLimits, *,
                   capture: Callable[[int], Capture[BgraFrame]], device: AuthorizedDevice,
                   controls: Callable[[Callable[[str], None]], Controls],
                   encoder: AvEncoder = AvEncoder(), input_domain: str = "default",
                   precision_waiter: Callable | None = None,
                   maps_for: Callable[[FrameRef], tuple[DisplayMap, ...]] | None = None) -> Desktop[BgraFrame]:
    """Build a single grant. Factories must not start capture or send input during setup."""
    profile = offer.device_profile
    if (not options.matches_profile(profile)
            or any(getattr(offer, name) is not getattr(options, name) for name in OFFER_FLAGS)):
        raise PermissionError("native input differs from accepted profile")

    def mapped(frame, monitors):
        # Bind the physical mapping once, while publishing the source frame.
        return MappedBinding.from_displays(frame, monitors, maps_for(frame))

    if offer.grant.input and options.type_paste and not callable(getattr(device, "paste", None)):
        raise TypeError("accelerated typing requires a paste device")
    codec, prepare = SessionEncoder.for_offer(encoder, offer)
    source = capture(encoder.fps)
    timer = None
    try:
        if offer.grant.audio:
            audio_source(source)
        join = getattr(source, "join", None)
        minimized = getattr(source, "minimized", None) if profile.target == "window" else None
        if options.timeline and precision_waiter is not None:
            timer = precision_waiter()
        executor = InputExecutor.native(
            offer.grant, device, input_domain=input_domain, options=options,
            manual_priority=offer.manual_priority, limits=limits, report_progress=True,
            clear_queue=offer.clear_queue,
            timer=timer, binding=Binding.make if maps_for is None else mapped)
    except BaseException as error:
        # The worker owns its timer only once construction succeeds.
        if timer is not None:
            with cleanup_step(error, "timer close"):
                timer.close()
        with cleanup_step(error, "capture stop"):
            source.stop()
        raise
    return Desktop(source, codec, executor, controls, join=join, prepare=prepare,
                   minimized=minimized)
