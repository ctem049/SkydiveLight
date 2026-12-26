"""Offline adapter example. No native OS events, screen, audio, network or credentials."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep

from client.application import DesktopApplication, run_application
from client.app.approval import StartIntent
from client.app.controller import SessionController
from client.app.preferences import LocalOptions
from client.app import SessionView
from client.capture import BgraFrame
from client.capture.clock import CaptureClock
from client.input.geometry import DisplayMap
from client.media.av import AvEncoder
from client.platform import BackendCapabilities
from client.platform.native import native_desktop
from client.session.options import CLIENT_FLAGS, DevicePolicy
from shared.events import Action, Basis, FrameRef, Receipt
from shared.protocol.desktop import DesktopCatalog, DesktopProfile, DesktopSupport
from shared.protocol.preferences import Preferences

from deployment.config import load

SOURCE = (0, 0, 640, 360)
NATIVE = (-320, 0, 0, 180)
CAPS = BackendCapabilities("macos", "synthetic", frozenset({"display"}),
                           frozenset({"input", "manual_priority", "local_stop"}))


class Capture:
    stopped = False

    async def frames(self, grant):
        clock = CaptureClock(0, perf_counter_ns(), 60_000)
        at = clock.at(0, now_ns=perf_counter_ns())
        self.frame = FrameRef(grant.scope, 1, "generated", at, *SOURCE[2:])
        yield self.frame, BgraFrame(bytes(640 * 360 * 4), SOURCE)
        await asyncio.Event().wait()  # The session cancels this iterator on stop.

    def rect_for(self, frame):
        if frame != self.frame:
            raise PermissionError("unknown capture")
        return SOURCE

    def maps_for(self, frame):
        return (DisplayMap(self.rect_for(frame), NATIVE),)

    def stop(self):
        self.stopped = True


class Recorder:
    """In-memory device. Never replace permit() with an earlier check."""
    cleanup_failed = False
    position = NATIVE[:2]

    def bind_submit(self, permit):
        self.permit = permit

    def check(self, monitors, kind, point=None):
        if monitors != (NATIVE,):
            raise PermissionError("changed display")
        return "synthetic-focus"

    def move(self, x, y):
        self.permit()
        self.position = (x, y)

    def cursor(self):
        return self.position

    def cleanup_up(self, key):
        raise AssertionError("the fixture never presses a key")

    def unexpected(self, *args):
        raise AssertionError("unexpected fixture action")

    down = up = scroll = text = unexpected


class LocalStop:
    def __init__(self, emit):
        self.emit = emit

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    close = stop


class Devices:
    """Static display. A real adapter must pin picker identity and recheck on OS submit."""
    full_desktop = False
    labels = ("模拟屏幕", "Synthetic display")
    target = None

    def __init__(self, app, encoder):
        self.encoder = AvEncoder(**encoder)
        self.recorder = Recorder()
        self.capture = Capture()

    def scope(self):
        return ("display", "generated", 1)

    def layout(self):
        return (SOURCE,)

    async def probe(self):
        await self.encoder.probe()

    def backend(self, grant, controls, selection, microphone):
        self.dialect = controls.action_protocol
        return self

    def capabilities(self):
        return CAPS

    def describe(self, options):
        return DesktopProfile("macos", "display", self.dialect, options.timeline)

    def open(self, offer, options, limits):
        return native_desktop(offer, options, limits, encoder=self.encoder,
                              capture=lambda fps: self.capture, controls=LocalStop,
                              device=self.recorder, maps_for=self.capture.maps_for)


class OfflinePeer:
    """Replace this entire demo peer with deployment.client.launch in the real app."""
    receipt = None

    async def inspect(self, *, warm):
        return DesktopCatalog(Preferences("QWEN", "en", 1., True, "auto", 128),
                              ("language",), 128, False, True, False,
                              DesktopSupport(("macos",), ("short_js",)))

    async def connect(self, offer):
        self.offer = offer
        self.queue = asyncio.Queue()
        return self

    async def send_video(self, video):
        if not video.data:
            raise ValueError("no encoded frame")
        basis = Basis("demo", 0, video.frame)
        await self.queue.put(Action("op/1", 0, basis, "mousemove", '{"x":200,"y":120}'))

    async def commands(self):
        while (event := await self.queue.get()) is not None:
            yield event

    async def report(self, event):
        if isinstance(event, Receipt):
            self.receipt = event
            await self.queue.put(None)

    async def close(self):
        pass


def wait_until(condition):
    deadline = monotonic() + 10
    while not condition():
        if monotonic() >= deadline:
            raise TimeoutError("synthetic session timed out")
        sleep(.005)


def panel(start, *, settings, expected_model, **kwargs):
    """Stand-in for a user click. This panel must only be used with the in-memory fixture."""
    wait_until(settings.poll)
    controller = SessionController(start, settings)
    try:
        intent = StartIntent.capture(settings, input=True, audio=False, overlay=False,
                                     microphone=False, display=False)
        view = controller.authorize(intent, expected_model, prepare=lambda view: None,
                                    show=lambda view, downgraded: None)
        if not isinstance(view, SessionView):
            raise RuntimeError("synthetic authorization unavailable")
        wait_until(lambda: view.snapshot().done)
        controller.retire(view)
        if view.snapshot().error:
            raise RuntimeError(view.snapshot().error)
    finally:
        controller.close()


def demo(dialect):
    config = load(Path(__file__).with_name("macos-client.toml"), desktop=False)
    app = config["client"] = {**CLIENT_FLAGS, **config["client"], "action_protocol": dialect}
    devices = Devices(app, config.get("encoder", {}))
    binding = DesktopApplication("macos", lambda *_: devices, panel, capabilities=CAPS)
    policy = DevicePolicy.from_config(config, capabilities=CAPS)
    peer = OfflinePeer()
    with TemporaryDirectory() as root:
        app["preferences_path"] = root
        run_application(binding, config.get("encoder", {}), app, models={None: "QWEN"}, addresses={},
                        policy=policy, local=LocalOptions.from_local(app, policy.options),
                        open_channel=lambda route: peer, direct_connect=None,
                        prefer_config=False)
    if (not peer.receipt or peer.receipt.status != "completed" or not devices.capture.stopped
            or peer.offer.device_profile.dialect != dialect or devices.recorder.position != (-220, 60)):
        raise RuntimeError("synthetic adapter verification failed")
    return devices.recorder.position


if __name__ == "__main__":
    print("short_js", demo("short_js"), "synthetic only")
