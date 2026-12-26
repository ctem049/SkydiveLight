"""Selection persistence without desktop access, credentials or live connections."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from client.app.macos.choices import Choices, restore_preferences, target_key
from client.platform.macos.geometry import Surface, Target
from shared.protocol.preferences import Catalog, Preferences


DEFAULT = Preferences("QWEN", "zh", 1., True, "1/1", 100)


class LocalChoices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "choices.json"
        self.config = Path(tmp.name) / "client.toml"
        self.config.write_text("dummy = 'do not copy'")
        self.state = Choices(self.path)

    def save(self, route="one", target="display-key"):
        self.state.save(self.config, sha256(self.config.read_bytes()).hexdigest(), route, "short_js",
                        DEFAULT, target=target)

    def test_restart_and_forget(self):
        self.save()
        state = Choices(self.path)
        self.assertEqual(state.startup_path(), self.config)
        self.assertNotIn("do not copy", self.path.read_text())
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        row = state.profile("one", "short_js", "QWEN")
        self.assertEqual(set(row), {"target", "settings"})
        state.forget()
        self.assertIsNone(Choices(self.path).startup_path())

    def test_default_store_reads_only_its_own_file(self):
        self.save()
        home = self.path.parent
        original = self.path.read_bytes()
        with patch.object(Path, "home", return_value=home):
            with patch.object(Path, "read_text", side_effect=FileNotFoundError) as read:
                self.state = Choices()
                read.assert_called_once_with(encoding="utf8")
            self.assertEqual(self.state.path, home / "Library/Application Support/skydivelight/choices.json")
            self.assertIsNone(self.state.startup_path())
            self.assertFalse(self.state.path.exists())
            self.save(target="current")
            self.assertEqual(Choices().profile("one", "short_js", "QWEN")["target"], "current")
            self.state.forget()
            self.assertFalse(self.state.path.exists())
            self.assertEqual(Choices().data, {})
            self.state.path.write_text("{")
            self.assertIsNone(Choices().startup_path())
            self.assertEqual(self.path.read_bytes(), original)

    def test_invalid_scale_is_never_converted_to_a_fixed_canvas(self):
        cat = Catalog(DEFAULT, ("scale",), 100, False, False, False)
        self.assertEqual(restore_preferences(cat, {"settings": {"scale": "legacy"}}), DEFAULT)
        self.assertEqual(restore_preferences(cat, {"settings": {"scale": "fixed"}}),
                         replace(DEFAULT, scale="fixed"))

    def test_destination_protocol_and_model_isolation(self):
        self.save()
        for name, protocol, model in (("one", "short_js", "DEEPSEEK"), ("one", "legacy", "QWEN"),
                                      ("two", "short_js", "QWEN")):
            self.assertFalse(self.state.profile(name, protocol, model))
        self.save("two", "other")
        self.assertEqual(self.state.profile("one", "short_js", "QWEN")["target"], "display-key")
        self.assertEqual(self.state.profile("two", "short_js", "QWEN")["target"], "other")
        self.config.write_text("dummy = 'new'")
        self.assertIsNone(self.state.startup_path())
        self.save()
        self.assertFalse(self.state.profile("two", "short_js", "QWEN"))

    def test_profiles_with_device_grants_are_rejected(self):
        self.save()
        self.save("two")
        data = json.loads(self.path.read_text())
        for row in data["profiles"].values():
            row.update(screen=True, input=True, mic="old", paste=True, overlay=True, peer="old")
        self.path.write_text(json.dumps(data))
        self.state = Choices(self.path)
        for route in ("one", "two"):
            self.assertEqual(self.state.profile(route, "short_js", "QWEN"), {})
        self.save("two")
        self.assertEqual(len(json.loads(self.path.read_text())["profiles"]), 1)
        for row in json.loads(self.path.read_text())["profiles"].values():
            self.assertEqual(set(row), {"target", "settings"})

    def test_speech_and_session_languages_are_independent_of_device_settings(self):
        catalog = Catalog(DEFAULT, ("language", "asr_language"), 100, True, True, True)
        prefs = replace(DEFAULT, language="en", asr_language="zh")
        self.state.save(self.config, sha256(self.config.read_bytes()).hexdigest(), "one", "short_js", prefs)
        saved = Choices(self.path).profile("one", "short_js", "QWEN")
        self.assertEqual(restore_preferences(catalog, saved), prefs)
        self.assertEqual(restore_preferences(replace(catalog, editable=("language",)), saved),
                         replace(prefs, asr_language=None))

    def test_hidden_values_follow_the_current_server(self):
        cat = Catalog(DEFAULT, ("early", "show_progress"), 100, True, False, False)
        stale = dict(early=not DEFAULT.early, show_progress=not DEFAULT.show_progress)
        self.assertEqual(restore_preferences(cat, {"settings": stale}), DEFAULT)

    def test_policy_change(self):
        cat = Catalog(DEFAULT, ("scale",), 100, True, False, False)
        values = dict(hz=1.75, thinking=500, early=False, scale="1/2")
        self.assertEqual(restore_preferences(cat, dict(settings=values)), replace(DEFAULT, scale="1/2"))
        self.path.write_text("{")
        self.assertIsNone(Choices(self.path).startup_path())

    @patch("client.platform.macos.bridge.display_uuid", side_effect=lambda i: str(i))
    def test_target_identity(self, _):
        a = Surface(1, 0, (0, 0, 300, 200), 2)
        b = Surface(2, 0, (300, 0, 600, 200), 2)
        self.assertNotEqual(target_key(Target("display", (a,))), target_key(Target("desktop", (a,))))
        self.assertNotEqual(target_key(Target("desktop", (a,))), target_key(Target("desktop", (a, b))))
