"""Public policy exercised with synthetic targets only. No device or account access."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock
import json
import os
import sys

from client.app.preferences import ProfileSettings
from client.app.windows._panel import Panel
from client.app.windows.options import WindowsOptions
from client.app.public import VISIBLE
from client.session.options import DevicePolicy
from deployment.client import client_options
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from tests.windows_controls.test_app import Variable

DEFAULTS = Preferences("QWEN", "en", 2., False, "fixed", 128,
                       early_voice=False, show_progress=False, reset_on_frame=True)
EDITABLE = ("language", "asr_language", "thinking", "early_voice",
            "early", "show_progress", "reset_on_frame", "continuous_task")
CAT = DesktopCatalog(DEFAULTS, EDITABLE, 512, True, True, True, DesktopSupport(("windows",), ("short_js",)))
ONE = ((0, 0, 1920, 1080),)


class PublicDesktop(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def profile(self):
        obj = ProfileSettings(None, self.directory, "en", visible=VISIBLE, layout=lambda: ONE,
                              microphone=NS(name="Synthetic"), local=client_options({"client": {"platform": "windows"}})[1])
        obj.load(CAT)
        return obj

    def check_model(self, value):
        self.assertEqual((value.show_progress, value.early_voice, value.early,
                          value.reset_on_frame, value.continuous_task), (False, False, False, True, False))

    def test_stale_profile_cannot_reverse_public_options(self):
        old = self.directory / "local.json"
        old.write_text(json.dumps(dict(action_protocol="legacy", warm_check=False, type_paste=False,
                                       mapping="vk", manual_priority=True, transport="source", game_mode=False,
                                       cross_screen_marks=True, record_overlay=False)), encoding="utf8")
        before = old.read_bytes()
        (self.directory / "QWEN.json").write_text(json.dumps(dict(
            hz=4., early=False, early_voice=False, reset_on_frame=True, continuous_task=False,
            show_progress=False, asr_language="zh")), encoding="utf8")
        prefs = self.profile()
        local = prefs.validate().local
        self.assertEqual(local, WindowsOptions(action_protocol="short_js", manual_priority=False,
                         type_paste=True, transport="canvas", warm_check=True, cross_screen_marks=False,
                         game_mode=True, mapping="paired", record_overlay=True))
        opts = DevicePolicy.from_config({"client": {}}).select(local.action_protocol, local=local)
        self.assertTrue(opts.type_paste and opts.game_mode)
        self.check_model(prefs.selected)
        self.assertEqual((prefs.selected.hz, prefs.selected.asr_language), (2., "zh"))
        with self.assertRaises(PermissionError):
            prefs.save(hz=3.)
        for name in ("mapping", "type_paste", "manual_priority", "record_overlay", "action_protocol",
                     "warm_check", "cross_screen_marks", "transport", "early", "early_voice", "show_progress", "reset_on_frame", "continuous_task"):
            with self.assertRaises(PermissionError):
                prefs.save(**{name: False})
        prefs.save(game_mode=False, language="zh", thinking=256)
        again = self.profile()
        self.assertFalse(again.local.game_mode)
        self.assertEqual((again.language, again.selected.thinking), ("zh", 256))
        self.assertEqual(old.read_bytes(), before)
        again.load(replace(CAT, defaults=replace(DEFAULTS, model="DEEPSEEK")))
        self.check_model(again.selected)
        self.assertFalse(again.local.game_mode)

    def test_missing_and_locked_preferences_are_respected(self):
        prefs = self.profile()
        prefs.load(replace(CAT, editable=("thinking",)))
        self.assertEqual(prefs.selected, DEFAULTS)
        prefs.load(DesktopCatalog(DEFAULTS, EDITABLE, 512, True, True, True,
                                  DesktopSupport(("macos",), ("short_js",))))
        self.assertEqual(prefs.incompatible, "platform")
        with self.assertRaises(PermissionError):
            prefs.validate()

    def test_explicit_settings_survive_loading_the_public_ui(self):
        config = dict(client=dict(platform="windows", transport="source", warm_check=False,
                                  mapping="vk", manual_priority=True, record_overlay=False,
                                  cross_screen_marks=True), input=dict(game_mode=False, type_paste=False))
        device, local = client_options(config)
        (self.directory / "public-local.json").write_text('{"game_mode":true}', encoding="utf8")
        prefs = ProfileSettings(None, self.directory, "en", visible=VISIBLE, local=local, configured_game=True)
        prefs.load(CAT)
        self.assertEqual(prefs.local, local)
        self.assertEqual((local.action_protocol, local.transport, local.mapping), ("short_js", "source", "vk"))
        self.assertTrue(local.manual_priority and local.cross_screen_marks)
        self.assertFalse(local.warm_check or local.type_paste or local.game_mode or local.record_overlay)
        self.assertFalse(device.type_paste or device.game_mode)
        self.assertEqual(prefs.selected, DEFAULTS)

    def test_preferences_store_persists_edits_only_and_ignores_hidden_user_settings(self):
        profile = self.profile()
        profile.save(thinking=256)
        self.assertFalse(profile.store.local_path.exists())
        profile.save(language="zh")
        path = self.directory / "public-local.json"
        self.assertEqual(json.loads(path.read_text()), {"language": "zh"})
        profile.save(game_mode=False)
        self.assertEqual(json.loads(path.read_text()), {"game_mode": False, "language": "zh"})
        path.write_text('{"game_mode":false,"language":"zh","mapping":"vk","warm_check":false}')
        reopened = self.profile()
        self.assertFalse(reopened.local.game_mode)
        self.assertEqual(reopened.language, "zh")
        self.assertTrue(reopened.local.warm_check)
        self.assertNotEqual(reopened.local.mapping, "vk")
        self.assertFalse((self.directory / "local.json").exists())

    def test_start_uses_available_capabilities_and_never_records(self):
        settings = self.profile()
        tk, ttk = Mock(), Mock()
        tk.BooleanVar = Variable
        ttk.Label.side_effect = ttk.Checkbutton.side_effect = lambda *a, **k: Mock(**k)
        start = Mock()
        panel = Panel(Mock(), tk, ttk, Mock(), start, "Test", "Peer", None, "en",
                      allow_overlay=True, overlay_target=object(), settings=settings)
        self.assertEqual([row.kwargs["text"] for row in ttk.Notebook.return_value.add.call_args_list],
                         ["General", "Observation"])
        labels = {call.kwargs.get("text") for call in ttk.Label.call_args_list}
        self.assertIn("Thinking budget", labels)
        self.assertNotIn("Observation rate", labels)
        switch, = ttk.Checkbutton.call_args_list
        self.assertIn("Game mode", switch.kwargs["text"])
        self.assertTrue(panel._can_record_overlay(ONE))
        self.assertFalse(panel._can_record_overlay(ONE * 2))
        self.assertFalse(panel._can_record_overlay(None))
        request = panel._selection()
        self.assertTrue(request.input and request.audio and request.overlay)
        approved = request.approve(settings, "QWEN", 1)
        self.assertTrue(approved.grant.input and approved.grant.audio and approved.grant.overlay)
        self.assertFalse(hasattr(approved, "record_run"))
        settings.load(replace(CAT, input=False, audio=False, overlay=False))
        restricted = panel._selection()
        self.assertFalse(restricted.audio or restricted.input or restricted.overlay)
        start.assert_not_called()


    @skipUnless(sys.platform == "win32" and os.getenv("SKYDIVELIGHT_TEST_WINDOW") == "1",
                "requires opt-in hidden Tk rendering")
    def test_real_window_two_languages_and_reopen(self):
        import tkinter as tk
        from tkinter import ttk
        from client.app.windows import _theme
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        start = Mock()
        settings = self.profile()
        panel = Panel(root, tk, ttk, None, start, "Synthetic", "Test server", None,
                      "en", settings=settings, icons=_theme.install(root, tk, ttk))
        panel._navigate("settings")
        root.update_idletasks()
        self.assertEqual([panel.tabs.tab(tab, "text") for tab in panel.tabs.tabs()],
                         ["General", "Observation"])
        toggle, = [w for w in panel.choices if isinstance(w, ttk.Checkbutton)]
        self.assertTrue(toggle.instate(["selected"]))
        toggle.invoke()
        panel._change("language", "zh")
        root.update_idletasks()
        self.assertEqual([panel.tabs.tab(tab, "text") for tab in panel.tabs.tabs()],
                         ["通用", "观察与推理"])
        toggle, = [w for w in panel.choices if isinstance(w, ttk.Checkbutton)]
        self.assertIn("游戏模式", toggle.cget("text"))
        self.assertTrue(toggle.instate(["!selected"]))
        self.assertFalse(self.profile().local.game_mode)
        start.assert_not_called()
