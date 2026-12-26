"""Follow public TOML settings through catalog selection and runtime resolution."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from client.app.public import VISIBLE
from client.defaults import WARM_CHECK
from client.input.contract import DEFAULT_INPUT, InputOptions
from client.session.options import DEFAULT_CHOICES, DEFAULT_LIMITS, DevicePolicy, SessionSettings
from deployment.client import client_options
from deployment.config import load, read_config
from deployment.doctor import check
from deployment.profiles import DESKTOP_SUPPORT, Profiles
from deployment.server import model_configs, server_options, speech_policy
from inference.api import Sampling
from inference.models import Model
from server.runtime.policy import catalog
from shared.protocol.preferences import DESKTOP_EDITS
from shared.wire import decode, encode
from tests.integration.test_preferences import OFFER
from tests.server.fakes import MockEngine

EXAMPLES = Path(__file__).resolve().parents[2] / "deployment" / "examples"


def options(model):
    cfg = load(EXAMPLES / "desktop-server.toml")
    for key in ("foreground", "background"):
        cfg[key].update(lease="sample", version="sample")
    cfg["server"]["model"] = model.name
    return cfg


class Configuration(IsolatedAsyncioTestCase):
    def test_continuous_task_and_explicit_english_recognizer(self):
        for model in Model:
            cfg = options(model)
            engine = MockEngine(model.name.lower())
            self.assertTrue(cfg["server"].pop("continuous_task"))
            for enabled in (None, True, False):
                for url in ("unix:///tmp/asr-en.sock", "tcp://speech.example.org:9000"):
                    with self.subTest(model=model, enabled=enabled, url=url):
                        if enabled is not None:
                            cfg["server"]["continuous_task"] = enabled
                        resolved = server_options(cfg)
                        policy = speech_policy(dict(
                            server=dict(editable=["language", "asr_language"]),
                            asr=dict(url="tcp://speech.example.org:9001"), asr_en=dict(url=url)))
                        profiles = Profiles(resolved, policy, (), connector=None)
                        selected = catalog(resolved["settings"], policy, DESKTOP_SUPPORT, scale="auto",
                                           audio=True, thresholds=(), caps=engine.capabilities,
                                           defaults=Sampling(reset_on_frame=False))
                        profiles.catalog = decode(encode(selected))
                        prefs = replace(selected.defaults, language="zh", asr_language="en")
                        offer = replace(OFFER, preferences=prefs)
                        active = profiles.resolve(offer)["settings"]
                        self.assertIs(active.continuous_task, True if enabled is None else enabled)
                        self.assertNotIn("continuous_task", selected.editable)
                        if url.startswith("unix:"):
                            self.assertEqual(profiles.speech_endpoint(offer), (policy["asr_en_socket"], None))
                        else:
                            self.assertEqual(profiles.speech_endpoint(offer), (None, policy["recognizer_en"].open))
                        other = replace(offer, preferences=replace(prefs, asr_language=None))
                        self.assertEqual(profiles.speech_endpoint(other),
                                         (None, policy["recognizer"].open))

    def test_unsupported_or_misplaced_options_are_not_silent(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "example.toml"
            for option in ('[server]\nplatforms=[]', '[server]\naction_protocols=["legacy"]',
                           '[client]\naction_protocol="legacy"', '[client]\ntap_ms=35',
                           '[server]\nearly_voices=true', '[server]\neditable=["continuous_task"]',
                           '[server]\neditable=["hz"]', '[server]\nmax_hz=5',
                           '[server]\nsuggested_hz=[1,2]', '[server]\neditable=["scale","scale"]',
                           '[client]\n[foreground]'):
                with self.subTest(option=option), self.assertRaises(ValueError):
                    path.write_text(option, encoding="utf8")
                    read_config(path)
        cfg = options(Model.QWEN)
        for invalid in ("js", ["exec_command"], ["js", "js"], [False]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                server_options(dict(cfg, sampling=dict(stream_names=invalid)))
        for names in ([], ["js"]):
            active = server_options(dict(cfg, sampling=dict(stream_names=names)))
            self.assertEqual(active["settings"].sampling.stream_names, tuple(names))
        del cfg["background"]
        cfg["memory"] = {}
        with self.assertRaisesRegex(ValueError, "background"):
            server_options(cfg)

    def test_platform_and_native_keys_are_unambiguous(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "client.toml"
            for platform, valid, invalid in (
                ("windows", 'mapping="vk"', ('show_cursor=false',)),
                ("macos", 'show_cursor=false', ('mapping="vk"', 'hwnd=1', 'microphone="default"',
                                                'record_overlay=true', 'preferences_path="tmp"')),
                ("linux", 'target="display"', ('show_cursor=true', 'microphone="default"',
                                               'record_overlay=false', 'mapping="scan"', 'allow_overlay=true')),
            ):
                body = f'[client]\nplatform="{platform}"\n{valid}\n'
                path.write_text(body, encoding="utf8")
                self.assertEqual(read_config(path)["client"]["platform"], platform)
                duplicate = f'[input]\nplatform="{platform}"'
                for setting in (*invalid, duplicate):
                    path.write_text(body + setting, encoding="utf8")
                    with self.subTest(platform=platform, setting=setting), self.assertRaises(ValueError):
                        read_config(path)
                with self.assertRaises(ValueError):
                    DevicePolicy.from_config(dict(client=dict(platform=platform), input=dict(platform=platform)))

    def test_asr_has_one_url_per_language(self):
        for name in ("asr", "asr_en"):
            with self.subTest(name=name):
                section = {name + "_socket": "/tmp/example"}
                with self.assertRaises(ValueError):
                    speech_policy(dict(server=section))
                with self.assertRaises(ValueError):
                    speech_policy({"server": {}, name: {"socket": "/tmp/example"}})
                with TemporaryDirectory() as root:
                    path = Path(root) / "server.toml"
                    path.write_text(f'[server]\n{name}_socket = "/tmp/example"\n', encoding="utf8")
                    with self.assertRaises(ValueError):
                        read_config(path)
        policy = speech_policy(dict(server={}, asr=dict(url="unix:///tmp/default.sock"),
                                    asr_en=dict(url="unix:///tmp/en.sock")))
        self.assertEqual(policy["asr_socket"], str(Path("/tmp/default.sock")))
        self.assertEqual(policy["asr_en_socket"], str(Path("/tmp/en.sock")))

    def test_platform_declaration_required_even_for_windows(self):
        from shared.protocol.desktop import PLATFORMS, selection_error
        from shared.protocol.failures import Rejection
        from shared.protocol.preferences import Catalog, Preferences
        plain = Catalog(Preferences("QWEN", "en", 1., True, "fixed", 128),
                        (), 512, True, True, False)
        with self.assertRaises(ValueError):
            encode(plain)
        with self.assertRaises(ValueError):
            decode(b'[1,"Catalog",{}]')
        for name in PLATFORMS:
            self.assertIs(selection_error(plain, name, "short_js"), Rejection.PLATFORM)

    def test_public_templates_and_model_variants(self):
        self.assertLessEqual(DESKTOP_EDITS, VISIBLE)
        for path in EXAMPLES.glob("*server.toml"):
            cfg = read_config(path)
            self.assertLessEqual(set(cfg["server"]["editable"]), VISIBLE)
            names = []
            for name, variant in model_configs(cfg):
                for role in ("foreground", "background"):
                    if role in variant:
                        variant[role].update(lease="sample", version="sample")
                names.append(server_options(variant)["settings"].model.name)
            self.assertEqual(names, ["QWEN", "DEEPSEEK"] if path.name == "multi-server.toml"
                             else [cfg["server"]["model"]])

    def test_client_examples_inherit_the_same_policy_as_an_empty_profile(self):
        for name, platform, overrides in (
            ("desktop", "windows", {}),
            ("url", "windows", {}),
            ("macos", "macos", {"game_mode": False}),
            ("x11", "linux", {"type_paste": False}),
        ):
            with self.subTest(name=name):
                cfg = read_config(EXAMPLES / f"{name}-client.toml")
                expected = replace(DEFAULT_INPUT, platform=platform, **overrides)
                self.assertEqual(InputOptions(platform=platform), expected)
                self.assertEqual(DevicePolicy.from_config(cfg).options, expected)
                self.assertEqual(SessionSettings.from_local(cfg["client"]).limits(), DEFAULT_LIMITS)
                self.assertFalse(cfg.get("encoder"))
                if platform == "linux":
                    from client.platform.linux.owner import Target
                    from deployment.x11 import selection
                    ui = selection(cfg, Target(":37", 512, 384), "QWEN")
                    self.assertEqual(ui.options, expected)
                    cfg["client"]["language"] = "zh"
                    self.assertEqual(selection(cfg, Target(":37", 512, 384), "QWEN").language, "zh")
                else:
                    device, ui = client_options(cfg)
                    self.assertEqual(device, expected)
                    self.assertEqual((device, ui), client_options({"client": {"platform": platform}}))
                self.assertEqual(ui.warm_check, WARM_CHECK)
                self.assertEqual(ui.transport, DEFAULT_CHOICES.transport)
                self.assertEqual(ui.manual_priority, DEFAULT_CHOICES.manual_priority)

    def test_launch_without_a_file_inherits_the_public_profile(self):
        from deployment.client import ClientLaunch
        from deployment.common import arguments
        from deployment.macos.connection import ConnectionManager

        with TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)), \
                patch("sys.argv", ["client"]):
            _, config, _ = arguments("client")
            windows = ClientLaunch(config)
            mac = ConnectionManager.direct(Path(root))
            self.assertEqual(windows.routes[None].location, mac.routes[None].location)
            for launch in (windows, mac):
                app = launch.app
                self.assertNotIn("action_protocol", app)
                self.assertEqual(client_options(launch.config),
                                 client_options({"client": {"platform": app["platform"]}}))

    def test_panel_defaults_and_user_overrides(self):
        for platform in ("windows", "macos"):
            _, ui = client_options(dict(client=dict(platform=platform)))
            self.assertFalse(ui.manual_priority)
            _, custom = client_options(dict(client=dict(platform=platform, manual_priority=True)))
            self.assertTrue(custom.manual_priority)
        device, ui = client_options(dict(client={}))
        self.assertTrue(device.game_mode and ui.record_overlay)
        device, ui = client_options(dict(client=dict(record_overlay=False), input=dict(game_mode=False)))
        self.assertFalse(device.game_mode or ui.record_overlay)

    async def test_doctor_validates_startup_options_before_runtime_import(self):
        cfg = read_config(EXAMPLES / "engine.toml")
        cfg["model"].update(version="sample", weights=str(EXAMPLES))
        cfg["service"]["lease"] = "sample"
        with patch("inference.vllm_backend.compatibility.check_runtime") as runtime:
            for invalid in (dict(continuous_idle_s=0, incremental_worker=True),
                            dict(continuous_idle_s=0, vision_prefetch="encoder"),
                            dict(incremental_worker=1), dict(vision_prefetch="invalid"),
                            dict(continuous_idle_s=-1), dict(append_reserve_tokens=512),
                            dict(max_model_len=False), dict(reasoning_effort="invalid")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    await check("engine", dict(cfg, engine={**cfg["engine"], **invalid}))
            runtime.assert_not_called()
            report = await check("engine", cfg)
            self.assertEqual(report["adapter"], "QWEN")
            runtime.assert_called_once_with("sample")
