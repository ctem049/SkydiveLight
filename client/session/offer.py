"""Construct the offer from the exact options passed to the device executor."""
from dataclasses import replace

from shared.events import Grant
from shared.protocol.desktop import WINDOWS, DesktopOffer

from ..input.contract import OFFER_FLAGS, InputOptions
from .options import DEFAULT_CHOICES


def desktop_offer(grant: Grant, monitors, options: InputOptions, *,
                  manual_priority=DEFAULT_CHOICES.manual_priority,
                  persistent_marks=DEFAULT_CHOICES.persistent_marks, voice_receipts=False,
                  profile=None, preferences=None, transport=DEFAULT_CHOICES.transport):
    if profile is None:
        profile = replace(WINDOWS, timeline=options.timeline)
    if not options.matches_profile(profile):
        raise ValueError("profile differs from local device options")
    # A scaled canvas needs a negotiated scale and a stable display layout.
    if (not grant.video or preferences is None or profile.target == "window"
            or profile.target == "display" and profile.platform == WINDOWS.platform):
        transport = "source"
    flags = {name: getattr(options, name) for name in OFFER_FLAGS}
    return DesktopOffer(grant, tuple(monitors), **flags, profile=profile, manual_priority=manual_priority,
               persistent_marks=grant.overlay and persistent_marks,
               voice_receipts=grant.audio and voice_receipts,
               preferences=preferences, transport=transport)
