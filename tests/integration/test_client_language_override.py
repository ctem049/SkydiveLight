"""Exercise launch preferences with a synthetic panel and no device grants."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from client.app.public import VISIBLE
from client.application import DesktopApplication
from deployment.client import launch
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from skydivelight import cli


CATALOG = DesktopCatalog(
    Preferences("QWEN", "en", 2., True, "auto", 128), ("language", "thinking"),
    512, False, False, False, DesktopSupport(("windows",), ("short_js",)))


class LaunchLanguage(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.saved = self.root / "public-local.json"
        self.saved.write_text('{"language": "en", "game_mode": true}', encoding="utf8")
        self.config = dict(
            client=dict(platform="windows", language="zh", target="desktop",
                        preferences_path=str(self.root)),
            network=dict(url="127.0.0.1:7443"), access=dict(mode="external"),
            rtc=dict(library="unused-synthetic-library"))

    def application(self, values):
        devices = SimpleNamespace(labels=("桌面", "Desktop"), target=None, full_desktop=True, layout=None)
        return DesktopApplication("windows", lambda *_: devices, lambda _, **kw: values.update(kw),
                                  visible=VISIBLE)

    def panel(self, language=None):
        values = {}
        launch(self.config, application=self.application(values), language_override=language)
        return values

    def test_explicit_language_overrides_only_this_launch(self):
        original = self.saved.read_bytes()
        panel = self.panel("zh")
        prefs = panel["settings"]
        prefs.load(CATALOG)
        self.assertEqual((panel["language"], panel["target_name"], prefs.selected.language),
                         ("zh", "桌面", "zh"))
        self.assertTrue(prefs.local.game_mode)
        prefs.save(thinking=256)
        self.assertEqual(self.saved.read_bytes(), original)
        again = self.panel()["settings"]
        again.load(CATALOG)
        self.assertEqual((again.language, again.selected.language, again.selected.thinking),
                         ("en", "en", 256))

    def test_ui_edits_survive_refresh_and_persist_normally(self):
        prefs = self.panel("zh")["settings"]
        prefs.load(CATALOG)
        prefs.save(language="en")
        prefs.load(CATALOG)
        self.assertEqual((prefs.language, prefs.selected.language), ("en", "en"))
        prefs.save(language="zh")
        self.assertEqual(self.panel()["language"], "zh")
        self.assertTrue(json.loads(self.saved.read_text(encoding="utf8"))["game_mode"])

    def test_language_lock_and_separate_asr_choice_still_apply(self):
        prefs = self.panel("zh")["settings"]
        prefs.load(replace(CATALOG, editable=("asr_language",)))
        self.assertEqual((prefs.language, prefs.selected.language), ("zh", "en"))
        prefs.save(asr_language="en")
        prefs.load(replace(CATALOG, editable=("language", "asr_language")))
        self.assertEqual((prefs.selected.language, prefs.selected.asr_language), ("zh", "en"))

    def test_direct_panel_does_not_mutate_the_launch_config(self):
        self.config["client"]["preflight"] = False
        panel = self.panel("en")
        self.assertIsNone(panel["settings"])
        self.assertEqual(panel["language"], "en")
        self.assertEqual(self.config["client"]["language"], "zh")

    def test_cli_distinguishes_toml_from_an_explicit_language(self):
        path = self.root / "client.toml"
        path.write_text('[client]\nplatform="windows"\nlanguage="zh"\npreferences_path="."\n'
                        '[network]\nurl="127.0.0.1:7443"\n[access]\nmode="external"\n', encoding="utf8")
        for extra, expected in (([], "en"), (["--language", "zh"], "zh")):
            values = {}
            with self.subTest(extra=extra), patch("deployment.client.resolve_application",
                                                  return_value=self.application(values)):
                cli.run(cli.parser().parse_args(["client", "--config", str(path), *extra]))
                values["settings"].load(CATALOG)
                self.assertEqual(values["language"], expected)
                self.assertEqual(values["settings"].selected.language, expected)

    def test_mac_receives_session_language_without_changing_finder_defaults(self):
        self.config["client"] = dict(platform="macos", language="en")
        with patch("deployment.client.sys", SimpleNamespace(platform="darwin")), \
                patch("deployment.macos.skydivelight.launch") as native:
            launch(self.config, language_override="zh")
        self.assertEqual(native.call_args.args[0]["client"]["language"], "zh")
        self.assertEqual(self.config["client"]["language"], "en")

    def test_headless_selection_uses_cli_language(self):
        from deployment.x11 import selection
        args = cli.parser().parse_args(["client", "--headless", "--language", "zh",
                                        "--model", "qwen", "--server", "127.0.0.1:7443",
                                        "--access", "external"])
        choice = selection(cli.config(args), SimpleNamespace(rect=(0, 0, 640, 480)), "QWEN")
        self.assertEqual(choice.language, "zh")
