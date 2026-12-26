"""Synthetic Mac adapter acceptance. No OS permissions, real input or external peers."""
from dataclasses import replace
from importlib.util import find_spec
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.app._display import Display
from client.app._session import Status
from client.app._status import ControlHints, session_summary
from client.app.approval import Pending, StartIntent
from client.app.preferences import LocalOptions, ProfileSettings
from client.application import DesktopApplication, LocalAdmission
from client.capture.clock import CaptureClock
from client.input.geometry import DisplayMap, MappedBinding
from client.platform.target import TargetIdentity
from client.session.device import run_device
from client.session.video import VideoSender
from client.session.options import DevicePolicy, SessionSettings
from deployment.client import launch
from deployment.config import load
from deployment.doctor import check
from deployment.examples.macos_demo import CAPS, SOURCE, demo
from deployment.profiles import DESKTOP_SUPPORT
from shared.events import FrameRef, Grant, Overlay, Scope
from shared.wire import decode
from tests import platform_contract
from .test_combinations import catalog
from .test_platform_backend import Portable

FILES = Path(__file__).resolve().parents[2] / "deployment" / "examples"
GRANT = Grant(Scope("generated", 1), video=True, input=True, audio=False, overlay=False)


def policy(**overrides):
    return DevicePolicy.from_config({"client": {"platform": "macos"}, "input": overrides},
                                    capabilities=CAPS)


class Adapter(unittest.TestCase):
    def settings(self, device_policy, *, target=None):
        local = LocalOptions.from_local({"transport": "source"}, device_policy.options)
        target = target or TargetIdentity(lambda: ("display", 1))
        admission = LocalAdmission(CAPS, device_policy, target, "display", False)
        settings = ProfileSettings(None, self.enterContext(TemporaryDirectory()), "en",
                                   local=local, platform="macos", admission=admission,
                                   layout=lambda: (SOURCE,), desktop=False)
        settings.load(catalog("QWEN"))
        return settings

    def test_only_omissions_are_resolved(self):
        for language in ("short_js",):
            g = policy().select(language)
            self.assertFalse(any((g.timed_keys, g.key_holds, g.mouse_holds, g.timeline,
                                  g.input_ownership, g.type_paste)))
        self.assertTrue(policy(type_paste=True).options.type_paste)
        self.assertTrue(DevicePolicy.from_config({"client": {}}).select("short_js").timeline)
        self.assertEqual(SessionSettings().frame_age_s, 60)
        self.assertEqual(SessionSettings.from_local(load(FILES / "macos-client.toml")["client"]).frame_age_s, 60)

    def test_both_selection_limits_still_apply(self):
        settings = self.settings(policy())
        self.assertEqual(settings.unavailable(input=True), set())
        self.assertEqual(settings.unavailable(audio=True, overlay=True), {"audio", "overlay"})
        settings.load(replace(catalog("QWEN"), input=False))
        self.assertEqual(settings.unavailable(input=True), {"input"})
        settings.load(catalog("QWEN"))
        settings.save(type_paste=True)
        self.assertTrue(settings.local.type_paste)
        self.assertEqual(settings.unavailable(input=True), {"type_paste"})
        intent = StartIntent.capture(settings, input=True, audio=False, overlay=False, microphone=False,
                                     display=False)
        self.assertIs(intent.approve(settings, "QWEN", 1), Pending.BLOCKED)
        self.assertFalse(replace(intent, input=False).approve(settings, "QWEN", 1).grant.input)

    def test_missing_stop_or_target_rejected_before_window(self):
        for caps in (replace(CAPS, features=frozenset()), replace(CAPS, targets=frozenset({"window"}))):
            factory, panel = Mock(), Mock()
            app = DesktopApplication("macos", factory, panel, capabilities=caps)
            with self.assertRaises(PermissionError):
                launch(load(FILES / "macos-client.toml"), application=app)
            factory.assert_not_called()
            panel.assert_not_called()

    def test_explicit_config_reaches_real_launcher(self):
        config = load(FILES / "macos-client.toml")
        config["input"]["type_paste"] = True
        with TemporaryDirectory() as tmp:
            config["client"]["preferences_path"] = tmp
            devices = Mock(full_desktop=False, labels=("屏幕", "Screen"))
            devices.initial_microphone.return_value = ((), None)
            devices.layout.return_value = (SOURCE,)
            devices.scope.return_value = ("display", 2)
            def panel(start, *, settings, **kw):
                settings.load(catalog("QWEN"))
                self.assertEqual(settings.unavailable(input=True), {"type_paste"})
            launch(config, application=DesktopApplication("macos", lambda *_: devices, panel, capabilities=CAPS))
            devices.backend.assert_not_called()

    def test_target_change_before_grant(self):
        stamp = ["A"]
        target = TargetIdentity(lambda: ("display", stamp[0]))
        settings = self.settings(policy(), target=target)
        settings.validate()
        stamp[0] = "B"
        with self.assertRaises(PermissionError):
            settings.validate()
        with self.assertRaises(ValueError):
            TargetIdentity(lambda: ("display", []))

    def test_target_rechecked_before_publication_even_without_input(self):
        ids = [("display", 3)]
        identity = TargetIdentity(lambda: ids[0])
        desktop = Mock(check_target=identity.check)
        sender = VideoSender(replace(GRANT, input=False), desktop, (SOURCE,))
        frame = FrameRef(GRANT.scope, 1, "first", 1, 640, 360)
        sender._bind_video(frame)
        ids[0] = ("display", 4)
        with self.assertRaises(PermissionError):
            sender._bind_video(replace(frame, seq=2))
        desktop.input.bind.assert_not_called()

    def test_layout_recheck(self):
        settings = self.settings(policy(), target=TargetIdentity(lambda: ("display", 1)))
        settings.layout = lambda: ((-640, 0, 0, 360),)
        with self.assertRaises(ValueError):
            settings.validate()

    def test_all_supported_platforms_use_js(self):
        self.assertNotIn("platforms", load(FILES / "multi-server.toml")["server"])
        for platform in ("windows", "macos", "linux"):
            self.assertTrue(DESKTOP_SUPPORT.accepts(platform, "short_js"))
            self.assertFalse(DESKTOP_SUPPORT.accepts(platform, "legacy"))

    def test_local_controls_and_platform_messages(self):
        state = Status(paused=True, voice_notice="saved")
        for zh in (True, False):
            grant = replace(GRANT, audio=True)
            hints = ControlHints(("停止按钮", "Stop button"), ("继续按钮", "Resume button"))
            text = session_summary(zh, grant, state, 0, hints)[1]
            self.assertIn(hints.stop[not zh], text)
            self.assertIn(hints.edit[not zh], text)
            self.assertNotIn("F10", session_summary(zh, grant, state, 0)[1])

    @unittest.skipUnless(find_spec("av"), "PyAV extra")
    def test_offline_adapter_uses_js(self):
        self.assertEqual(demo("short_js"), (-220, 60))
        with self.assertRaises(ValueError):
            demo("legacy")


class Mapping(unittest.TestCase):
    def test_integer_anchor_and_stale_clock(self):
        anchor = 2**54 + 5
        clock = CaptureClock(anchor, 3_000_000_000, 48000)
        self.assertEqual(clock.at(anchor + 960, now_ns=3_030_000_000), 3_020_000_000)
        with self.assertRaises(ValueError):
            clock.at(anchor + 960, now_ns=3_010_000_000)
        with self.assertRaises(TypeError):
            clock.at(float(anchor), now_ns=3_030_000_000)

    def test_ink_matches_clicks_and_rejects_replaced_frame(self):
        case, _ = platform_contract.vectors("macos", extended=True)
        events = [decode(json.dumps(record).encode()) for record in case["wire"]]
        offer, frame = events[:2]
        binding = MappedBinding.from_displays(frame, offer.monitors,
                                              (DisplayMap(offer.monitors[0], case["native"]),))
        display = Display(offer.grant)
        ink, clear = [e for e in events if isinstance(e, Overlay)]
        display.post(ink)
        mark, = display.read().marks
        self.assertEqual(mark.project(binding), ((-1180, 180), (-1080, 200)))
        self.assertEqual(mark.project(binding)[0], binding.point(200, 360))
        with self.assertRaises(ValueError):
            mark.project(replace(binding, frame=replace(frame, seq=13)))
        display.post(clear)
        self.assertFalse(display.read().marks)

    def test_cross_screen_is_explicit_and_gaps_are_rejected(self):
        frame = FrameRef(GRANT.scope, 2, "map", 3, 1600, 360)
        second = (960, 0, 1600, 360)
        binding = MappedBinding.from_displays(frame, (SOURCE, second), (
            DisplayMap(SOURCE, (-320, 0, 0, 180)), DisplayMap(second, (0, 0, 640, 360))))
        points = ((200, 120), (1100, 100))
        with self.assertRaises(ValueError):
            binding.project_points(frame, points)
        self.assertEqual(binding.project_points(frame, points, cross_screen=True), ((-220, 60), (140, 100)))
        with self.assertRaises(ValueError):
            binding.project_points(frame, ((800, 5),), cross_screen=True)

    def test_extended_round_trips_and_negative_offset(self):
        cases = platform_contract.vectors(extended=True)
        self.assertEqual(len(cases), 8)
        for case in cases:
            platform_contract.check(case)
            event = next(e for e in case["wire"] if e[2].get("phase") == "append")
            event[2]["offset"] += 1
            with self.assertRaises(ValueError):
                platform_contract.check(case)


class DeviceBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_target_changes_during_open_stop_before_connection(self):
        backend = Portable()
        backend.capabilities = lambda: CAPS
        identity = TargetIdentity(lambda: ("display", len(backend.opened)))
        opener = AsyncMock()
        with self.assertRaisesRegex(PermissionError, "target changed"):
            await run_device(GRANT, backend, options=policy().options, opener=opener, identity=identity)
        opener.assert_not_awaited()
        backend.closed.assert_awaited_once()
        self.assertTrue(backend.source.closed)
        self.assertEqual(backend.source.video_runs, 0)

    async def test_missing_abi_and_no_online_fallback(self):
        config = load(FILES / "macos-client.toml")
        config["rtc"]["library"] = str(Path(__file__))
        with self.assertRaises(ValueError):
            await check("client", config, local_media=True, online=True)
        with patch("deployment.doctor.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "PyAV"):
                await check("client", config, local_media=True)
        with patch("deployment.doctor.find_spec", return_value=True), \
                patch("transport._native.c.CDLL", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "ABI"):
                await check("client", config, local_media=True)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("av"), "RTC library and PyAV")
    async def test_real_media_local_only(self):
        config = load(FILES / "macos-client.toml")
        config["rtc"]["library"] = os.environ["SKYDIVELIGHT_RTC_LIBRARY"]
        config["encoder"] = {"video_codec": "libx264"}
        with patch("deployment.client.Connection", side_effect=AssertionError):
            result = await check("client", config, local_media=True)
        self.assertEqual((result["h264"], result["opus_samples"]), ("libx264", 960))
        self.assertEqual(result["devices"], "not_probed")
        self.assertEqual(result["native_launcher"], "macos" if sys.platform == "darwin" else "external_required")
