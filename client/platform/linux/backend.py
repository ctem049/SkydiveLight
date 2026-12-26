"""Grant-specific hardware assembly, shared by dedicated X11 desktops and isolated Xvfb."""
from contextlib import ExitStack
from dataclasses import replace
from functools import partial

from ...diagnostics import cleanup_step
from ...media.av import AvEncoder
from ..capabilities import X11
from ..native import native_desktop
from .capture import Capture
from .input import Device, XTest
from .owner import Controls
from .x11 import Link, ScreenReader, defer_close


class X11Backend:
    def __init__(self, owner, grant, selection, *, encoder=AvEncoder(),
                 audio=None, shared=True):
        if (not grant.video or grant.overlay or grant.audio != (audio is not None)
                or selection.profile.platform != "linux" or selection.profile.target != "display"
                or selection.monitors != (owner.target.rect,) or selection.options.platform != "linux"):
            raise PermissionError("expected one exclusive X11 display and exact local grant")
        self.owner, self.grant, self.selection = owner, grant, selection
        self.encoder, self.audio, self.shared = encoder, audio, shared
        self._used = False

    def layout(self):
        self.owner.check()
        return self.selection.monitors

    def describe(self, options):
        if self.selection.options != options:
            raise PermissionError("unapproved input options")
        return self.selection.profile

    def capabilities(self):
        features = X11.features if self.grant.input else frozenset({"local_stop", "canvas", "audio"})
        return replace(X11, features=features if self.audio else features - {"audio"})

    def open(self, offer, options, limits):
        if (self._used or offer.grant != self.grant or offer.monitors != self.layout()
                or offer.device_profile != self.describe(options)):
            raise PermissionError("stale or changed desktop offer")
        self.capabilities().validate(offer, game_mode=options.game_mode)
        self._used = True
        closing = ExitStack()
        try:
            display = Link(self.owner)
            closing.callback(display.close)
            api = None
            if offer.grant.input:
                commands = Link(self.owner)
                closing.callback(commands.close)
                if (commands.server, commands.root) != (display.server, display.root):
                    raise PermissionError("X11 server changed during setup")
                api = XTest(commands)
            reader = ScreenReader(display, shared=self.shared)
            closing.callback(reader.close)
            capture = Capture(self.grant, self.owner, reader, self.encoder.fps, self.audio)
            desktop = native_desktop(
                offer, options, limits, encoder=self.encoder, capture=lambda _: capture,
                device=Device(api), controls=partial(Controls, self.owner),
                input_domain=self.owner.target.display)
        except BaseException as error:
            with cleanup_step(error, "X11 initialization"):
                closing.close()
            raise

        def drain(timeout):
            # Called after the common executor has released its owned edges.
            if not capture.join(timeout):
                failure = TimeoutError("X11 capture did not exit")
                with cleanup_step(failure, "X11 capture interrupt"):
                    display.interrupt()
                if not capture.join(1):
                    # Never detach the shared segment while the producer can touch it.
                    defer_close(partial(capture.join, None), closing.close)
                    raise failure
            # Producer failures already stopped the session via the control callback.
            # Only real teardown errors belong in this path.
            closing.close()
            return True

        return replace(desktop, join=drain)
