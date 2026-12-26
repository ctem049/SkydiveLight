"""One-line deployment regression. Synthetic residents and no hardware or network beyond loopback."""
import asyncio
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deployment.engine import options
from deployment.server import server_options, speech_policy
from inference.api import RGB
from inference.ipc import Grid, Resident, connect
from inference.models import Model
from inference.vllm_backend.engine import prepare_options
from skydivelight import cli, speech
from skydivelight.settings import ENGINE_VERSION
from tests.engine.resident_fixture import Fixture
from tools import install, quickstart


def parse(*argv):
    return cli.parser().parse_args(list(map(str, argv)))


def preview(*argv):
    return cli.config(parse(*argv, "--print-config"))


class Launch(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        env = patch.dict(os.environ, SKYDIVELIGHT_HOME=root.name)
        env.start()
        self.addCleanup(env.stop)

    def test_isolated_build_excludes_stale_modules(self):
        root = self.root
        (root / "inference").mkdir()
        (root / "build/lib").mkdir(parents=True)
        (root / "demo").mkdir()
        (root / "build/lib/removed.py").write_text("stale")
        (root / "demo/installed.py").touch()
        (root / "demo/asset.png").touch()
        (root / "inference/LICENSE").touch()
        (root / "inference/pyproject.toml").touch()
        (root / "README.md").touch()
        (root / "LICENSE").touch()
        (root / "pyproject.toml").write_text(
            '[tool.setuptools.packages.find]\ninclude = ["demo"]\n'
            '[tool.setuptools.package-data]\ndemo = ["*.png"]\n')
        with quickstart.package_source(root) as source:
            self.assertNotEqual(source, root)
            self.assertFalse((source / "build").exists())
            self.assertTrue((source / "demo/asset.png").is_file())
            self.assertTrue((source / "demo/installed.py").is_file())
        self.assertEqual((root / "build/lib/removed.py").read_text(), "stale")
        self.assertFalse(source.exists())

    def test_empty_environment_is_not_modified(self):
        with redirect_stdout(StringIO()) as output:
            for args in (["server", "--with-asr"], ["runtime", "--current"], ["client"]):
                install.install([*args, "--dry-run"])
            cli.main(["runtime", "--background", "shared", "--print-config"])
            cli.main(["download", "qwen", "--dry-run"])
        self.assertIn("vllm[audio]", output.getvalue())
        self.assertIn("Qwen/Qwen4-35B-A3B", output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_current_install_and_conflicting_vllm(self):
        with patch("tools.quickstart.run") as run, patch("tools.install.metadata.version", return_value="old"):
            args = parse("serve")
            args.use_installed_vllm = False
            with self.assertRaisesRegex(ValueError, "separate environment"):
                install.current("engine", args, ["./inference"])
            run.assert_not_called()
            install.current("runtime", args, ["./inference", ".[server]"])
            command = run.call_args_list[0].args
            self.assertEqual(command[:4], (Path(sys.executable), "-m", "pip", "install"))
            self.assertNotIn("--upgrade", command)
            self.assertNotIn("venv", command)

    def test_existing_build_does_not_install_another_wheel(self):
        with patch("tools.quickstart.run") as run, patch("tools.install.metadata.version", return_value="operator"):
            args = parse("serve")
            args.use_installed_vllm = True
            install.current("engine", args, install.packages("engine", args))
            self.assertNotIn(quickstart.VLLM, run.call_args_list[0].args)
        self.assertIn(ENGINE_VERSION.replace("+", "%2B"), quickstart.VLLM)

    def test_shared_version_and_default_streaming(self):
        for name, tp in (("qwen", 1), ("deepseek", 4)):
            cfg = preview("serve", self.root, "--model", name)
            opts = options(cfg)
            target = server_options(preview("runtime", "--model", name))["foreground"]
            self.assertEqual(opts["model"].value, target.model)
            self.assertEqual(opts["version"], target.version)
            self.assertEqual(opts["options"]["tp"], tp)
            for key in ("continuous_idle_s", "vision_prefetch", "incremental_worker"):
                self.assertNotIn(key, opts["options"])
            for idle in (None, "0"):
                flags = [] if idle is None else ["--continuous-idle-s", idle]
                config = preview("serve", self.root, "--model", name, *flags)
                prepared, *_ = prepare_options(opts["model"], self.root, **config["engine"])
                self.assertEqual("worker_cls" in prepared, idle is None)

    def test_ordinary_deepseek_and_explicit_cuda_selection(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="6,3"):
            cfg = preview("serve", "DeepSeek-local", "--tp", 2, "--port", 9101, "--dp", 1,
                          "--gpu-memory-utilization", .8, "--max-model-len", 64000)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,3")
        self.assertEqual(cfg["model"]["adapter"], "deepseek")
        self.assertEqual(cfg["engine"]["tp"], 2)
        self.assertEqual(cfg["engine"]["tuning"]["gpu_memory_utilization"], .8)
        self.assertEqual(cfg["service"]["url"], "tcp://127.0.0.1:9101")

    def test_explicit_host_build_checks_tools_before_building_the_image(self):
        with (patch("tools.install.sys.platform", "linux"), patch("tools.install.platform.machine", return_value="x86_64"),
              patch("tools.runtime_native.requirements", side_effect=ValueError("missing cmake")),
              patch("tools.daily_image.build") as build, self.assertRaisesRegex(ValueError, "missing cmake")):
            install.install(["server", "--daily-image", "--host-build"])
        build.assert_not_called()

    def test_sampling_is_preserved_across_launcher_and_engine(self):
        path = self.root / "engine.toml"
        model = '[model]\nweights="weights"\n[engine.sampling]\nthinking=96\ntemperature=0.55\n'
        path.write_text(model + '[sampling]\nseed=100\n')
        for flags, budget in (([], 96), (["--thinking-budget", "256"], 256)):
            cfg = preview("serve", "--config", path, *flags)
            self.assertEqual(options(cfg)["options"]["sampling"],
                             {"thinking": budget, "temperature": .55, "seed": 100})
        path.write_text(model + '[sampling]\nthinking=80\n')
        with self.assertRaisesRegex(ValueError, "duplicate sampling"):
            preview("serve", "--config", path)

    def test_codex_threshold_is_not_recomputed_when_overriding_context(self):
        path = self.root / "harness.toml"
        path.write_text('[cli]\ncontext_window=131072\nauto_compact_token_limit=30000\n')
        for window in (131072, 262144):
            cfg = preview("harness", "--config", path, "--context-window", window)
            self.assertEqual(server_options(cfg)["cli"].auto_compact_token_limit, 30000)
        with self.assertRaisesRegex(ValueError, "auto_compact_token_limit"):
            preview("harness", "--config", path, "--context-window", 20000)

    def test_cli_cannot_silently_disable_explicit_tls(self):
        path = self.root / "trusted.toml"
        path.write_text('[access]\nmode="trusted"\n')
        for role in ("client", "harness"):
            with self.assertRaisesRegex(ValueError, "downgrade"):
                preview(role, "--config", path, "--access", "external")
        with self.assertRaisesRegex(ValueError, "offline"):
            preview("doctor", "client", "--local-media", "--online")

    def test_headless_named_route_uses_the_selected_pin_and_explicit_tls_identity(self):
        from deployment.addresses import destinations
        path = self.root / "client.toml"
        path.write_text('[network]\nserver_name="peer.invalid"\n[client]\nplatform="linux"\n'
                        'deployment="live"\n[deployments.live]\nmodel="QWEN"\nurl="127.0.0.1:7443"\n')
        call = ["client", "--headless", "--config", path, "--display", ":9", "--width", 800,
                "--height", 600, "--control-fd", 3, "--share-video"]
        with (patch.dict(os.environ, SKYDIVELIGHT_SERVER="another.invalid:8123"),
              patch("deployment.x11._launch") as launch):
            for flags in ([], ["--model", "qwen"]):
                cli.run(parse(*call, *flags))
                args, cfg = launch.await_args.args
                self.assertEqual(args.model, "QWEN")
                route = destinations(cfg)["live"]
                self.assertTrue(route.fixed_identity)
                self.assertEqual(route.network["server_name"], "peer.invalid")
                self.assertEqual(route.network["host"], "127.0.0.1")
            with self.assertRaisesRegex(ValueError, "pinned"):
                cli.run(parse(*call, "--model", "deepseek"))
            self.assertEqual(launch.await_count, 2)

    def test_environment_is_below_explicit_configuration(self):
        with patch.dict(os.environ, SKYDIVELIGHT_ENGINE="localhost:9010",
                        SKYDIVELIGHT_BACKGROUND="shared", SKYDIVELIGHT_SERVER="box.invalid:7443"):
            cfg = preview("harness")
            self.assertEqual(cfg["foreground"]["url"], "tcp://localhost:9010")
            self.assertEqual(cfg["background"], cfg["foreground"])
            self.assertEqual(preview("client")["network"]["url"], "box.invalid:7443")
            self.assertNotIn("background", preview("runtime", "--background", "off"))
            path = self.root / "host.toml"
            path.write_text('[foreground]\nurl="tcp://localhost:9099"\n')
            source = preview("runtime", "--config", path)
            self.assertEqual(source["background"], source["foreground"])
            self.assertEqual(source["foreground"]["url"], "tcp://localhost:9099")

    def test_overrides_preserve_mixed_case_tls_for_each_role(self):
        path = self.root / "service.toml"
        for role, flag, section in (("client", "--server", "network"),
                                    ("harness", "--engine", "foreground"),
                                    ("harness", "--asr", "asr")):
            with self.subTest(flag=flag):
                path.write_text(f'[{section}]\nurl="TlS://example.invalid:9044"\n')
                with self.assertRaisesRegex(ValueError, "downgrade"):
                    preview(role, "--config", path, flag, "localhost:9044")
                dest = "TLS://localhost:9044"
                cfg = preview(role, "--config", path, flag, dest)
                self.assertEqual(cfg[section]["url"], dest)
                if role == "client":
                    self.assertEqual(cfg["access"]["mode"], "trusted")

    def test_toml_preserves_tls_and_paths(self):
        path = self.root / "runtime.toml"
        path.write_text('[network]\nurl="tls://localhost:8881"\n[server]\nmodel="QWEN"\n'
                        '[cli]\nexecutable="bin/codex"\n[foreground]\nversion="existing"\n'
                        'lease="example-secret"\nrank=1\nurl="tls://test.invalid:9002"\n')
        args = ["runtime", "--config", path, "--port", "7444", "--hz", "3"]
        cfg = preview(*args)
        self.assertEqual(cfg["access"]["mode"], "trusted")
        self.assertEqual(cfg["network"]["url"], "tls://localhost:7444")
        self.assertEqual(cfg["foreground"]["rank"], 1)
        # The config loader resolves its parent, including Windows 8.3 TEMP aliases.
        self.assertEqual(Path(cfg["cli"]["executable"]), path.parent.resolve() / "bin/codex")
        with redirect_stdout(StringIO()) as output:
            cli.main([*map(str, args), "--print-config"])
        self.assertNotIn("example-secret", output.getvalue())
        with self.assertRaises(ValueError):
            preview(*args, "--engine", "other.invalid:9090")

    def test_daily_version_and_socket_options(self):
        from skydivelight.settings import DAILY_VERSION
        for model in ("deepseek", "qwen"):
            engine = preview("serve", self.root, "--model", model, "--daily-image",
                             "--socket", "/private/run/vision.sock")
            cfg = preview("harness", "--model", model, "--daily-image",
                          "--engine", "unix:///private/run/vision.sock", "--background", "shared")
            self.assertEqual(engine["model"]["version"], DAILY_VERSION)
            self.assertEqual(cfg["foreground"]["version"], DAILY_VERSION)
            self.assertEqual(cfg["background"], cfg["foreground"])
            self.assertEqual(options(engine)["path"], server_options(cfg)["foreground"].path)
            self.assertNotIn("continuous_task", cfg["server"])
        for flag, state in (("--continuous-task", True), ("--no-continuous-task", False)):
            self.assertIs(preview("harness", flag)["server"]["continuous_task"], state)
        for path, flags in (("relative.sock", []), ("/private/vision.sock", ["--port", "9080"])):
            with self.assertRaises(ValueError):
                preview("serve", self.root, "--socket", path, *flags)
        config = self.root / "bad.toml"
        for key in ("asr_socket", "asr_en_socket", "unknown"):
            config.write_text(f'[server]\n{key}="old.sock"\n')
            with self.assertRaises(ValueError):
                preview("harness", "--config", config, "--asr", "localhost:9100")

    def test_daily_installer_is_explicit_and_keeps_the_wheel(self):
        from tools import daily_image
        for extra, yes, no in ((["--daily-image"], daily_image.BASE, quickstart.VLLM),
                               ([], quickstart.VLLM, daily_image.BASE)):
            with redirect_stdout(StringIO()) as out:
                install.install(["server", "--with-asr", "--dry-run", *extra])
            self.assertIn(yes, out.getvalue())
            self.assertNotIn(no, out.getvalue())
            self.assertIn("vllm[audio]", out.getvalue())
            self.assertIn("download", out.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_sparse_config_keeps_preset_and_negotiated_capabilities(self):
        from deployment.profiles import DESKTOP_SUPPORT
        from inference.api import Sampling, SessionOptions
        from server.runtime.policy import catalog, memory_thresholds
        from shared.wire import encode, decode
        from tests.server.fakes import MockEngine
        path = self.root / "port.toml"
        for name in ("qwen", "deepseek"):
            for preset in ("daily", "simple"):
                with self.subTest(model=name, preset=preset):
                    flags = ["--model", name, "--preset", preset]
                    path.write_text("[service]\nport=7333\n")
                    engine = preview("serve", self.root, "--config", path, *flags)
                    self.assertEqual(engine, preview("serve", self.root, "--port", 7333, *flags))
                    data = options(engine)["options"]
                    defaults = SessionOptions(**data["sampling"]).apply(Sampling(False), supports_reset=True)
                    self.assertEqual(defaults.thinking, 512)
                    if name == "deepseek":
                        self.assertTrue(data["tuning"]["engram_config"]["cpu_offload"])
                    path.write_text("[network]\nport=7222\n")
                    host = preview("harness", "--config", path, *flags)
                    self.assertEqual(host, preview("harness", "--port", 7222, *flags))
                    opts = server_options(host)
                    live, policy = opts["settings"], host["server"]
                    self.assertTrue(live.continuous_task)
                    self.assertEqual(live.memory.limit, data["max_model_len"])
                    self.assertEqual(opts["foreground"], opts["background"])
                    menu = catalog(live, policy, DESKTOP_SUPPORT, scale=opts["scale"], audio=False,
                                   thresholds=memory_thresholds(live.memory, policy),
                                   caps=MockEngine(name).capabilities, defaults=defaults)
                    menu = decode(encode(menu))
                    self.assertEqual((menu.defaults.hz, menu.defaults.thinking), (2., 512))
                    self.assertNotIn("hz", menu.editable)
                    self.assertTrue({"language", "scale", "thinking"} <= set(menu.editable))
                    self.assertTrue(menu.overlay)
                    self.assertFalse(menu.input)
                    # A separately configured resident can raise its own budget.
                    tuned = catalog(live, policy, DESKTOP_SUPPORT, scale=opts["scale"], audio=False,
                                    thresholds=(), caps=MockEngine(name).capabilities,
                                    defaults=replace(defaults, thinking=1024))
                    self.assertEqual(tuned.defaults.thinking, 1024)

    def test_multi_model_routes_never_share_another_models_resident(self):
        from deployment.server import model_configs
        path = self.root / "routes.toml"
        path.write_text('[foreground]\nurl="tcp://localhost:9000"\n[models.DEEPSEEK.foreground]\nurl="tcp://localhost:9001"\n'
                        '[models.DEEPSEEK.cli]\ncontext_window=131072\n')
        host = preview("harness", "--config", path, "--daily-image")
        routes = {k: server_options(v) for k, v in model_configs(host)}
        self.assertEqual(set(routes), {"QWEN", "DEEPSEEK"})
        self.assertNotEqual(routes["QWEN"]["foreground"], routes["DEEPSEEK"]["foreground"])
        for key, threshold in (("QWEN", 393216), ("DEEPSEEK", 49152)):
            self.assertEqual(routes[key]["foreground"], routes[key]["background"])
            self.assertEqual(routes[key]["settings"].memory.threshold, threshold)

    def test_explicit_overrides_and_background_opt_out(self):
        path = self.root / "custom.toml"
        path.write_text('background=false\n[server]\neditable=[]\nallow_overlay=false\n'
                        'continuous_task=false\n[sampling]\nthinking=96\n[observation]\nhz=6\n')
        host = preview("harness", "--config", path)
        self.assertIsNone(server_options(host)["settings"].memory)
        host = preview("harness", "--config", path, "--background", "shared", "--hz", 9)
        live = server_options(host)["settings"]
        self.assertEqual((live.cadence.hz, live.sampling.thinking), (9, 96))
        self.assertFalse(live.continuous_task)
        self.assertFalse(host["server"]["allow_overlay"])
        self.assertFalse(host["server"]["editable"])
        self.assertGreaterEqual(preview("harness", "--thinking-budget", 1024)["server"]["max_thinking"], 1024)
        with self.assertRaisesRegex(ValueError, "max_thinking"):
            preview("harness", "--thinking-budget", 768, "--max-thinking", 512)
        path.write_text('[engine]\nspeculative="off"\n[engine.tuning]\nengram_config={cpu_offload=false}\n')
        cfg = preview("serve", self.root, "--model", "deepseek", "--config", path)
        self.assertFalse(cfg["engine"]["tuning"]["engram_config"]["cpu_offload"])
        self.assertNotIn("speculative", cfg["engine"])
        self.assertNotIn("draft_tokens", cfg["engine"])

    def test_observation_rate_is_owned_by_the_server(self):
        for model in ("qwen", "deepseek"):
            with self.subTest(model=model):
                cfg = preview("harness", "--model", model)
                self.assertNotIn("hz", cfg.get("observation", {}))
                self.assertNotIn("hz", cfg["server"]["editable"])
                self.assertNotIn("max_hz", cfg["server"])
                target = preview("harness", "--model", model, "--hz", 8.5)
                self.assertEqual(server_options(target)["settings"].cadence.hz, 8.5)

    def test_harness_alias_and_windows_libraries(self):
        self.assertEqual(preview("harness"), preview("runtime"))
        self.assertEqual(parse("doctor", "harness").role, "runtime")
        with patch("sys.platform", "win32"):
            cfg = preview("client", "--server", "example.invalid:7443")
            self.assertEqual(Path(cfg["client"]["capture_library"]).name, "skydivelight_capture.dll")

    def test_default_profiles_reach_the_model_adapters(self):
        (self.root / "tokenization_qwen4.py").touch()
        for name, method, count, tp in (("qwen", "mtp", 3, 1), ("deepseek", "dspark", 5, 4)):
            with self.subTest(model=name):
                flags = ["--trust-local-tokenizer"] if name == "qwen" else []
                cfg = preview("serve", self.root, "--model", name, *flags)
                self.assertEqual(cfg, preview("serve", self.root, "--model", name, "--preset", "daily", *flags))
                engine = options(cfg)
                actual, *_ = prepare_options(engine["model"], self.root, **cfg["engine"])
                self.assertEqual(actual["tensor_parallel_size"], tp)
                self.assertEqual(actual["max_model_len"], 1048576)
                self.assertEqual(actual["speculative_config"]["method"], method)
                self.assertEqual(actual["speculative_config"]["num_speculative_tokens"], count)
                self.assertEqual(actual["per_request_spec_decode_metrics"], "summary")
                self.assertTrue(actual["enable_prefix_caching"])
                self.assertIn("worker_cls", actual)
                if name == "qwen":
                    self.assertEqual(actual["kv_cache_dtype"], "nvfp4")
                    self.assertEqual(actual["attention_config"], {"indexer_kv_dtype": "fp8"})
                    self.assertEqual(actual["prefix_match_unit"], 64)
                    self.assertEqual(actual["gpu_memory_utilization"], .91)
                    self.assertEqual((actual["max_num_seqs"], actual["max_num_batched_tokens"]), (40, 8192))
                    self.assertFalse(actual["enable_flashinfer_autotune"])
                    graphs = actual["compilation_config"]
                    self.assertEqual(len(graphs["prefill_cudagraph_capture_token_sizes"]), 53)
                    self.assertEqual(graphs["max_prefill_cudagraph_capture_tokens"], 3328)
                    self.assertEqual(graphs["decode_cudagraph_capture_request_sizes"][-1], 40)
                    self.assertEqual(preview("serve", self.root, "--model", name, "--port", 9001,
                                             *flags)["engine"], cfg["engine"])
                else:
                    self.assertEqual(actual["engram_config"], {"cpu_offload": True})
                    self.assertEqual(actual["max_num_seqs"], 128)
                    self.assertNotIn("kv_cache_dtype", actual)
                    self.assertNotIn("gpu_memory_utilization", actual)
                host = preview("harness", "--model", name, "--background", "shared")
                self.assertEqual(host["cli"]["context_window"], actual["max_model_len"])
                self.assertEqual(host["cli"]["auto_compact_token_limit"], 850000)
                self.assertEqual(host["server"]["language"], "en")
                self.assertEqual(preview("harness", "--language", "zh")["server"]["language"], "zh")
                self.assertNotIn("continuous_task", host["server"])
                self.assertEqual(host["memory"]["threshold"], 393216)
                from server.runtime.policy import memory_thresholds
                limits = memory_thresholds(server_options(host)["settings"].memory, host["server"])
                self.assertEqual(limits, (393216, 65536, 98304, 131072, 196608, 262144, 327680))

    def test_simple_preset_stays_simple_with_or_without_toml(self):
        for name in ("qwen", "deepseek"):
            flags = ["--model", name, "--preset", "simple"]
            cfg = preview("serve", self.root, *flags)
            actual, *_ = prepare_options(options(cfg)["model"], self.root, **cfg["engine"])
            host = preview("harness", *flags, "--background", "shared")
            self.assertEqual(actual["max_model_len"], 131072)
            self.assertEqual(host["cli"]["context_window"], 131072)
            self.assertEqual(host["memory"]["threshold"], 49152)
            self.assertEqual(actual["gpu_memory_utilization"], .90)
            self.assertFalse({"kv_cache_dtype", "prefix_match_unit", "speculative_config",
                              "compilation_config"} & actual.keys())
        path = self.root / "operator.toml"
        path.write_text('[model]\nweights="models"\nadapter="qwen"\n[engine]\nmax_model_len=222222\n'
                        '[engine.tuning]\ngpu_memory_utilization=0.82\n')
        engine = preview("serve", "--config", path, "--preset", "simple")["engine"]
        self.assertEqual(engine["tuning"], {"gpu_memory_utilization": .82})
        self.assertEqual(engine["max_model_len"], 222222)
        self.assertNotIn("speculative", engine)
        daily = preview("serve", "--config", path)["engine"]
        self.assertEqual(daily["speculative"], "mtp")
        self.assertEqual(daily["tuning"]["gpu_memory_utilization"], .82)
        self.assertEqual(daily["max_model_len"], 222222)
        self.assertEqual(daily, preview("serve", "--config", path, "--preset", "daily")["engine"])

    def test_daily_overrides_are_independent(self):
        cfg = preview("serve", self.root, "--model", "qwen", "--speculative", "off",
                      "--kv-cache-dtype", "auto", "--max-num-seqs", 8, "--enforce-eager")
        actual, *_ = prepare_options(Model.QWEN, self.root, **cfg["engine"])
        self.assertEqual(actual["kv_cache_dtype"], "auto")
        self.assertEqual(actual["max_num_seqs"], 8)
        self.assertTrue(actual["enforce_eager"])
        self.assertFalse({"speculative_config", "per_request_spec_decode_metrics", "attention_config",
                          "prefix_match_unit", "compilation_config"} & actual.keys())
        for name, wrong in (("deepseek", "mtp"), ("qwen", "dspark")):
            with self.assertRaises(ValueError):
                preview("serve", self.root, "--model", name, "--speculative", wrong)
            with self.assertRaises(ValueError):
                preview("serve", self.root, "--model", name, "--speculative", "off", "--draft-tokens", 3)
        self.assertEqual(preview("serve", self.root, "--model", "qwen",
                                 "--draft-tokens", 2)["engine"]["draft_tokens"], 2)
        with self.assertRaises(ValueError):
            preview("serve", self.root, "--model", "deepseek", "--kv-cache-dtype", "nvfp4")

    def test_compaction_alternatives(self):
        auto = preview("runtime")
        self.assertEqual(auto["background"], auto["foreground"])
        self.assertEqual(auto["memory"]["threshold"], 393216)
        opts = server_options(preview("runtime", "--preset", "simple", "--background", "shared"))
        self.assertEqual(opts["foreground"], opts["background"])
        self.assertEqual(opts["settings"].memory.threshold, 49152)
        cfg = preview("runtime", "--background", "localhost:9001", "--background-rank", 1,
                      "--context-window", 1048576, "--compact-timeout", 45)
        opts = server_options(cfg)
        self.assertNotEqual(opts["foreground"], opts["background"])
        self.assertEqual(opts["background"].rank, 1)
        self.assertEqual(opts["settings"].memory.threshold, 393216)
        self.assertEqual(opts["settings"].memory.timeout, 45)
        self.assertNotIn("memory", preview("runtime", "--background", "off"))
        for extra in (["--background", "off", "--compact-threshold", "12000"], ["--background", "shared", "--preset", "simple",
                                                        "--compact-threshold", "131072"]):
            with self.assertRaises(ValueError):
                preview("runtime", *extra)

    def test_unauthenticated_remote_inference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "lease-file"):
            preview("runtime", "--engine", "other.invalid:9000")
        with self.assertRaisesRegex(ValueError, "lease-file"):
            preview("serve", self.root, "--host", "0.0.0.0")
        self.assertFalse(preview("runtime")["server"]["allow_input"])
        cfg = preview("runtime", "--allow-input", "--asr", "localhost:9100", "--asr-en", "localhost:9101")
        self.assertIn("asr_language", cfg["server"]["editable"])
        self.assertEqual(speech_policy(cfg)["recognizer_en"].port, 9101)
        with self.assertRaisesRegex(ValueError, "both"):
            speech_policy(preview("runtime", "--asr-en", "localhost:9101"))

    def test_guis_never_receive_headless_grants(self):
        with self.assertRaises(ValueError):
            preview("client", "--allow-input")
        with patch("deployment.client.launch") as launch:
            cli.run(parse("client", "--server", "box.invalid:7443", "--language", "zh"))
        args, kw = launch.call_args
        self.assertTrue(kw["prefer_config"])
        self.assertEqual(args[0]["client"]["language"], "zh")
        self.assertEqual(args[0]["network"]["url"], "box.invalid:7443")
        with self.assertRaisesRegex(ValueError, "control-fd"):
            cli.run(parse("client", "--headless"))

    def test_asr_explicit_backend(self):
        cfg = preview("asr", self.root, "--port", "9123", "--tp", 2)
        self.assertEqual(cfg["listen"], "tcp://127.0.0.1:9123")
        self.assertEqual(cfg["tp"], 2)
        for args in (["--upstream", "socket"], ["--backend", "nemotron", "--tp", 1],
                     ["--startup-timeout", 0]):
            with self.assertRaises(ValueError):
                preview("asr", self.root, *args)
        with self.assertRaises(RuntimeError):
            cli.require_speech({"asr_status": {"en": "timeout"}})

    def test_credentials_do_not_appear_in_preview(self):
        path = self.root / "config.toml"
        path.write_text('[service]\nlease="example-secret"\n[model]\nweights="models"\n'
                        'adapter="qwen"\nversion="existing"\n[engine]\ntp=2\n')
        cfg = cli.run(parse("serve", "--config", path, "--tp", "3", "--print-config"))
        self.assertNotIn("example-secret", str(cfg))
        self.assertEqual(cfg["engine"]["tp"], 3)
        self.assertEqual(cfg["model"]["version"], "existing")


@unittest.skipUnless(sys.platform == "linux", "Linux process and Unix permissions")
class Loopback(unittest.IsolatedAsyncioTestCase):
    async def test_conda_cuda_library(self):
        from skydivelight.cuda import runtime_env
        with TemporaryDirectory() as folder:
            prefix = Path(folder)
            (prefix / "conda-meta").mkdir()
            toolkit = prefix / "lib/python3.12/site-packages/nvidia/cu13"
            for rel in ("bin/nvcc", "lib/libcudart.so.13", "include/cuda_runtime.h"):
                file = toolkit / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch(mode=0o700)
            env = runtime_env(prefix / "bin/python", {"PATH": "/absent"})
            link = Path(env["LIBRARY_PATH"].split(":")[0]) / "libcudart.so"
            self.assertEqual(link.resolve(), toolkit / "lib/libcudart.so.13")
            self.assertFalse((toolkit / "lib/libcudart.so").exists())

    async def test_daily_unix_socket_both_models(self):
        from tools import daily_image
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "models"
            data.mkdir()
            for model in Model:
                path = root / "ipc" / (model.name.lower() + ".sock")
                args = ["serve", str(data), "--model", model.name, "--daily-image", "--socket", str(path)]
                with self.assertRaisesRegex(ValueError, "dedicated private"):
                    daily_image.command([*args[:-1], str(root / "unsafe.sock")], uid=os.getuid(),
                                        gid=os.getgid(), devices="2,3", directory=root)
                cmd = daily_image.command(args, uid=os.getuid(), gid=os.getgid(), devices="2,3", directory=root)
                self.assertIn('"device=2,3"', cmd)
                self.assertIn(f"type=bind,src={path.parent},dst={path.parent}", cmd)
                self.assertIn(f"type=bind,src={data},dst={data},readonly", cmd)
                engine = options(cli.config(parse(*args)))
                fixture = Fixture(model)
                fixture.capabilities = replace(fixture.capabilities, interrupt_public_output=True)
                resident = Resident(fixture, lease=engine["lease"], version=engine["version"])
                self.addAsyncCleanup(resident.close)
                async with resident.listen(engine["path"]):
                    host = cli.config(parse("harness", "--daily-image", "--model", model.name, "--engine",
                                            "unix://" + str(path), "--background", "shared"))
                    opts = server_options(host)
                    self.assertEqual(opts["foreground"], opts["background"])
                    self.assertEqual(engine["lease"], opts["foreground"].lease)
                    target = replace(opts["foreground"], grid=Grid(256, 256, 1))
                    async with connect(target) as channel:
                        self.assertEqual(channel.capabilities.model_id, model.value)
                        session = channel.session()
                        rgb = RGB(1, 256, 256, bytes([7]) * (256 * 256 * 3))
                        with patch.object(fixture, "initial", wraps=fixture.initial) as initial:
                            await session.prefill([dict(test=0)], images=[rgb])
                            self.assertEqual(initial.call_args.args[1][0].pixels, rgb.pixels)
                        self.assertEqual(session.frame_counts, (1, 0))
                    for wrong in (dict(lease="invalid"), dict(version=ENGINE_VERSION)):
                        with self.assertRaises(ValueError):
                            async with connect(replace(opts["foreground"], **wrong)):
                                self.fail("accepted wrong credentials or engine version")
            insecure = root / "shared"
            insecure.mkdir()
            insecure.chmod(0o755)
            with self.assertRaises(ValueError):
                options(cli.config(parse("serve", folder, "--socket", str(insecure / "unsafe.sock"))))

    async def test_real_lease_and_resident_both_models(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, SKYDIVELIGHT_HOME=folder):
            for model in Model:
                cfg = cli.config(parse("serve", folder, "--model", model.name))
                engine = options(cfg)
                backend = Fixture(model)
                backend.capabilities = replace(backend.capabilities, interrupt_public_output=True)
                resident = Resident(backend, lease=engine["lease"], version=engine["version"])
                self.addAsyncCleanup(resident.close)
                network = engine["network"]
                network.port = 0
                async with network.listen(resident.accept_network) as server:
                    port = server.sockets[0].getsockname()[1]
                    call = parse("runtime", "--model", model.name, "--engine", f"localhost:{port}")
                    # An ephemeral port needs the same lease as the test listener.
                    path = Path(folder) / "run"
                    (path / f"engine-{port}.lease").write_text(engine["lease"])
                    (path / f"engine-{port}.lease").chmod(0o600)
                    opts = server_options(cli.config(call))
                    async with connect(opts["foreground"]) as channel:
                        self.assertEqual(channel.capabilities.model_id, model.value)
                        await channel.session().prefill([dict(test=0)])
                    with self.assertRaises(ValueError):
                        async with connect(replace(opts["foreground"], lease="wrong")):
                            self.fail("accepted mismatched lease")

    async def test_child_exit_failure_timeout_and_normal_shutdown(self):
        async def delayed():
            await asyncio.sleep(5)
        async def fail():
            raise TimeoutError
        for command, prompt, error in (("exit(3)", delayed, RuntimeError),
                                       ("import time; time.sleep(60)", fail, TimeoutError)):
            with self.assertRaises(error):
                await asyncio.wait_for(speech.supervise([sys.executable, "-c", command], os.environ, prompt), 3.)
        async def done():
            return
        await asyncio.wait_for(speech.supervise([sys.executable, "-c", "import time; time.sleep(60)"],
                                               os.environ, done), 3.)
