"""Local Windows choices for the GUI launcher. No TLS, server or inference imports."""
from threading import Lock

from client.media.av import AvEncoder
from client.platform.windows.capture import FullDesktop, Monitor, Window
from client.platform.windows.capture.device import worker_microphones
from client.platform.windows.session import WindowsBackend, WindowsHardware


class WindowsDevices:
    """Own local device identities. Recheck them against the frozen selection at open."""

    def __init__(self, app, encoder):
        self.dll = app.get("capture_library")
        self._discovery = Lock()
        self.encoder = AvEncoder(**encoder)
        self.full_desktop = app["target"] == "desktop"
        if self.full_desktop:
            self.labels = ("全部显示器", "All displays")
            self.target = FullDesktop()
        elif app["target"] == "window":
            self.target = Window(app["hwnd"])
            self.labels = (f"窗口 {self.target.hwnd:#x}", f"Window {self.target.hwnd:#x}")
        elif app["target"] == "monitor":
            self.target = Monitor(app["monitor"])
            self.labels = (f"显示器 {self.target.hmonitor:#x}", f"Display {self.target.hmonitor:#x}")
        else:
            raise ValueError("select desktop, window or monitor")
        self.layout = WindowsBackend(self.target).layout

    def microphones(self):
        # The picker and last-moment identity check both run on fresh MTA workers.
        # A cancelled grant may still have an outstanding driver call.
        if not self._discovery.acquire(blocking=False):
            raise RuntimeError("microphone check still running")
        try:
            return worker_microphones(dll=self.dll)
        finally:
            self._discovery.release()

    def initial_microphone(self):
        # No cached identity. The panel enumerates off the GUI thread at consent.
        return None

    async def probe(self):
        await self.encoder.probe()

    def scope(self):
        if isinstance(self.target, Window):
            from client.platform.windows.capture.geometry import window_owner
            return "window", self.target.hwnd, window_owner(self.target)
        if isinstance(self.target, Monitor):
            return "monitor", self.target.hmonitor
        return ("desktop",)

    def backend(self, grant, controls, selection, microphone):
        """Build a local factory only. The common session performs admission and opens it."""
        hardware = WindowsHardware(action_protocol=controls.action_protocol, mapping=controls.mapping,
                                   confirmed_layout=selection.layout if selection else None)
        endpoint = microphone.endpoint_id if grant.audio else None
        overlay = (selection.overlay_handle if grant.video and grant.overlay and selection
                   and selection.local.record_overlay and not isinstance(self.target, Window) else None)
        return WindowsBackend(self.target, hardware, self.encoder, self.dll, endpoint, overlay)
