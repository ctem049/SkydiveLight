"""Local overlay routing. All monitor, window and native IO is synthetic."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from client.app.preferences import SessionSelection
from client.app.windows.options import WindowsOptions
from client.platform.windows.capture import FullDesktop, Monitor, Window
from client.platform.windows.capture import device
from client.platform.windows.devices import WindowsDevices
from shared.events import Grant, Scope


class OverlayRouting(unittest.TestCase):
    def setUp(self):
        self.layout = ((Monitor(12), (0, 0, 600, 400)),)
        self.lib = SimpleNamespace(skydivelight_desktop=object(), skydivelight_video=object(),
                                   skydivelight_monitor_excluding=object())
        self.enterContext(patch.object(device.NativeDevice, "_load", return_value=self.lib))
        self.enterContext(patch.object(device, "_retain_runtime"))
        self.enterContext(patch.object(device, "physical_pixels", nullcontext))
        self.enterContext(patch.object(device, "monitors", side_effect=lambda: self.layout))
        self.enterContext(patch.object(device, "current_rect", return_value=self.layout[0][1]))
        self.enterContext(patch.object(device, "window_owner", return_value=(32, 33)))
        self.run_native = self.enterContext(patch.object(device, "_run"))

    def route(self, target, hwnd=912381):
        self.run_native.reset_mock()
        device.NativeDevice(target, None, overlay_hwnd=hwnd).video(target, 30, Mock(), Mock())
        self.run_native.assert_called_once()
        return self.run_native.call_args.args[:2]

    def test_opt_in_binds_only_the_owned_canvas_on_single_display(self):
        for target in (FullDesktop(), Monitor(12)):
            self.assertIs(self.route(target, None)[0], self.lib.skydivelight_video)
            fn, (monitor, canvas, fps) = self.route(target)
            self.assertIs(fn, self.lib.skydivelight_monitor_excluding)
            self.assertEqual((monitor.value, canvas.value, fps), (12, 912381, 30))
        self.assertIs(self.route(Window(31))[0], self.lib.skydivelight_video)

    def test_unsupported_modes_keep_original_protection(self):
        self.layout += ((Monitor(13), (600, 0, 900, 400)),)
        self.assertIs(self.route(FullDesktop())[0], self.lib.skydivelight_desktop)
        self.layout = ((Monitor(12), (0, 0, 20000, 1000)),)
        self.assertIs(self.route(FullDesktop())[0], self.lib.skydivelight_desktop)
        del self.lib.skydivelight_monitor_excluding
        self.assertIs(self.route(Monitor(12))[0], self.lib.skydivelight_video)

    def test_filter_failure_never_retries_as_unfiltered(self):
        self.run_native.side_effect = OSError("filter interrupted")
        with self.assertRaisesRegex(OSError, "filter interrupted"):
            self.route(FullDesktop())
        self.run_native.assert_called_once()
        self.assertIs(self.run_native.call_args.args[0], self.lib.skydivelight_monitor_excluding)

    def test_saved_preference_is_not_a_grant_or_a_window(self):
        devices = WindowsDevices({"target": "desktop"}, {})
        grant = Grant(Scope("synthetic", 1), True, False, False, True)
        options = WindowsOptions(record_overlay=True)
        selection = SessionSelection((), None, None, options, None, None, 912381)

        def selected(scope=grant, checked=selection):
            return devices.backend(scope, options, checked, None).overlay_hwnd

        self.assertEqual(selected(), 912381)
        self.assertIsNone(selected(replace(grant, overlay=False)))
        self.assertIsNone(selected(checked=replace(selection, local=WindowsOptions(record_overlay=False))))
        self.assertIsNone(selected(checked=replace(selection, overlay_handle=None)))
        self.assertIsNone(selected(checked=None))
