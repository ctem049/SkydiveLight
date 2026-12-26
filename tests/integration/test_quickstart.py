"""Check generated profiles with real loaders, without downloading models or opening devices."""
from argparse import ArgumentTypeError, Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deployment.addresses import desktop_network
from deployment.config import load
from deployment.engine import options
from deployment.server import server_options, speech_policy
from tools import quickstart as setup


class Quickstart(unittest.TestCase):
    def test_windows_reinstall_preserves_custom_capture_path_and_reports_bundled_library(self):
        native = self.root / "prebuilt"
        native.mkdir()
        for name in ("skydivelight_capture.dll", "datachannel.dll"):
            (native / name).write_bytes(b"stub")
        config = self.root / "client.toml"
        custom = b'[client]\ncapture_library = "custom.dll"\n'
        config.write_bytes(custom)
        with patch.object(setup, "environment", return_value=self.root / "python.exe"), \
                patch.object(setup, "run"), patch("builtins.print") as notice:
            setup.install_windows(self.root, native)
            self.assertEqual(config.read_bytes(), custom)
            notice.assert_called_once()
            self.assertIn("native/skydivelight_capture.dll", notice.call_args.args[0])
            config.unlink()
            setup.install_windows(self.root, native)
            setup.install_windows(self.root, native)
            notice.assert_called_once()
            self.assertIn("native/skydivelight_capture.dll", config.read_text(encoding="utf-8"))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.weights = self.root / "model snapshot"
        self.weights.mkdir()
        (self.weights / "config.json").write_text("{}")

    def args(self, model):
        return Namespace(address=setup.listener_address("127.0.0.1"), server_name=None, tls=False,
                         model=model, weights=self.weights,
                         trust_local_tokenizer=model == "qwen", asr_socket=None, gpus=[],
                         asr_model=None, asr_gpus=None, asr_gpu_memory_utilization=None)

    def test_gpu_and_speech_launch(self):
        for model, ids in (("qwen", "2"), ("deepseek", "2,0,1,3")):
            home = self.root / model
            home.mkdir()
            model_dir = home / "speech model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}")
            command = ["quickstart.py", "--home", str(home), "configure", "--host", "127.0.0.1",
                       "--model", model, "--weights", str(self.weights), "--gpus", ids,
                       "--asr-model", str(model_dir), "--asr-gpus", "4"]
            if model == "qwen":
                command.extend(["--trust-local-tokenizer", "--asr-gpu-memory-utilization", "0.4"])
            with (patch.object(setup.sys, "argv", command), patch.object(setup.sys, "platform", "linux"),
                  patch.dict(setup.os.environ, {"CUDA_VISIBLE_DEVICES": "7,6,5,4,3"}),
                  patch.object(setup, "runtime", return_value="1.2.3+test"),
                  patch.object(setup, "run") as run, patch.object(setup.os, "execve") as execute,
                  patch.object(setup.os, "execv") as gateway):
                setup.main()
                launcher = home / "venv-engine/bin/skydivelight-inference"
                launcher.parent.mkdir(parents=True)
                launcher.touch()
                setup.start(home, "engine")
                expected = "5" if model == "qwen" else "5,7,6,4"
                self.assertEqual(run.call_args_list[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"], expected)
                self.assertEqual(execute.call_args.args[2]["CUDA_VISIBLE_DEVICES"], expected)
                self.assertEqual(execute.call_args.args[0], launcher)
                with patch("deployment.services.local_lease", return_value="a" * 64):
                    engine = options(load(home / "engine.toml"))
                    data = load(home / "server.toml")
                    server_options(data)
                self.assertEqual(engine["options"]["tp"], len(ids.split(",")))
                asr_binary = home / "venv-asr/bin/vllm"
                asr_binary.parent.mkdir(parents=True)
                asr_binary.touch(mode=0o700)
                with patch("tools.launch_runtime.speech_socket"):
                    setup.start(home, "asr")
                _, argv, env = execute.call_args.args
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
                self.assertEqual(argv[1:3], ["serve", str(model_dir)])
                self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "1")
                if model == "qwen":
                    self.assertEqual(argv[-2:], ["--gpu-memory-utilization", "0.4"])
                else:
                    self.assertNotIn("--gpu-memory-utilization", argv)
                setup.start(home, "gateway")
                _, flags = gateway.call_args.args
                self.assertEqual(flags[flags.index("--listen") + 1], str(speech_policy(data)["asr_socket"]))
                self.assertEqual(flags[flags.index("--upstream") + 1], argv[argv.index("--uds") + 1])
                self.assertEqual(flags[flags.index("--model") + 1], argv[argv.index("--served-model-name") + 1])
                self.assertEqual(setup.os.environ["CUDA_VISIBLE_DEVICES"], "7,6,5,4,3")

    def test_invalid_selection(self):
        for value in ("-1", "0,0", "0,", "bad", "1,01", ""):
            with self.assertRaises(ValueError):
                setup.gpu_ids(value)
        with patch.dict(setup.os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abc"}):
            self.assertEqual(setup.device_env([0])["CUDA_VISIBLE_DEVICES"], "GPU-abc")
            with self.assertRaises(ValueError):
                setup.device_env([1])
        args = self.args("qwen")
        args.asr_gpu_memory_utilization = 0.4
        with self.assertRaisesRegex(ValueError, "--asr-model"):
            setup.configure(self.root, args)
        args.asr_gpu_memory_utilization = None
        args.asr_gpus = [1]
        with self.assertRaisesRegex(ValueError, "--asr-model"):
            setup.configure(self.root, args)
        args.asr_socket = self.root / "speech.sock"
        args.asr_model = self.weights
        with self.assertRaisesRegex(ValueError, "--asr-socket"):
            setup.configure(self.root, args)
        self.assertFalse((self.root / "launch.toml").exists())
        with self.assertRaisesRegex(ValueError, "--asr-model"):
            setup.start(self.root, "asr")

    def test_profiles(self):
        for model in ("qwen", "deepseek"):
            for voice in (False, True):
                with self.subTest(model=model, voice=voice):
                    home = self.root / f"{model}-{voice}"
                    home.mkdir()
                    args = self.args(model)
                    if voice:
                        args.asr_socket = home / "speech #1 音频.sock"
                        args.address = setup.listener_address("::1")
                    with patch.object(setup, "runtime", return_value="1.2.3+test"), patch.object(setup, "run") as run:
                        setup.configure(home, args)
                    self.assertEqual("--trust-local-tokenizer" in run.call_args_list[0].args, model == "qwen")
                    self.assertEqual([call.args[1] for call in run.call_args_list[1:]], ["engine", "server"])
                    data = load(home / "server.toml")
                    network = desktop_network(data["network"])
                    self.assertEqual(network["host"], "::1" if voice else "127.0.0.1")
                    self.assertEqual(network["server_name"], network["host"])
                    self.assertEqual(network["port"], 7443)
                    self.assertEqual(data["access"]["mode"], "external")
                    self.assertNotIn("server_name", data["network"])
                    self.assertNotIn("platforms", data["server"])
                    self.assertNotIn("action_protocols", data["server"])
                    self.assertFalse(data["server"]["allow_input"])
                    self.assertEqual("asr_socket" in speech_policy(data), voice)
                    self.assertNotIn("asr_socket", data["server"])
                    if voice:
                        self.assertEqual(set(data["asr"]), {"url"})
                        self.assertEqual(Path(speech_policy(data)["asr_socket"]), args.asr_socket)
                    with patch("deployment.services.local_lease", return_value="a" * 64):
                        engine = options(load(home / "engine.toml"))
                        server = server_options(data)
                    self.assertEqual(server["settings"].cadence.hz, 2.)
                    self.assertTrue(server["settings"].continuous_task)
                    self.assertNotIn("hz", data["server"]["editable"])
                    self.assertNotIn("max_hz", data["server"])
                    self.assertEqual(engine["weights"], self.weights)
                    self.assertEqual(engine["options"]["tp"], 1 if model == "qwen" else 4)
                    self.assertEqual(engine["options"]["trust_local_tokenizer"], model == "qwen")
                    self.assertEqual(engine["options"]["max_model_len"], server["cli"].context_window)
                    for key in ("path", "version", "lease"):
                        self.assertEqual(engine[key], getattr(server["foreground"], key))
                    self.assertEqual(engine["model"].value, server["foreground"].model)

    def test_server_install_modes(self):
        native = self.root / "native"
        native.mkdir()
        (native / "codex").touch()
        (native / "libdatachannel.so").touch()
        for speech in (True, False):
            with (patch.object(setup, "run") as run,
                  patch.object(setup, "environment", return_value=Path("python")) as install,
                  patch.object(setup.subprocess, "check_output", return_value="codex 0.150.1"),
                  patch.object(setup.shutil, "which", return_value="nvcc")):
                setup.install_server(self.root, speech, tls=speech)
                self.assertEqual(install.call_args_list[1].args[-1], ".[server,tls]" if speech else ".[server]")
            roles = [call.args[1] for call in install.call_args_list]
            self.assertEqual(roles, ["engine", "server"] + (["asr", "speech"] if speech else []))
            self.assertIn((Path("python"), "-m", "tests.engine.vllm_contract", "-v"),
                          [call.args for call in run.call_args_list])

    def test_trust_and_address(self):
        self.assertEqual(setup.listener_address("localhost").authority, "127.0.0.1:7443")
        self.assertEqual(setup.listener_address("fd00::1").authority, "[fd00::1]:7443")
        for address in ("0.0.0.0", "::", "192.0.2.10", "2001:db8::1"):
            self.assertEqual(setup.listener_address(address).host, address)
        for address in ("", "example.invalid", "192.0.2.10:7443", "192.0.2.999"):
            with self.assertRaises((ValueError, ArgumentTypeError)):
                setup.listener_address(address)
        for model in ("qwen", "deepseek"):
            args = self.args(model)
            args.trust_local_tokenizer = not args.trust_local_tokenizer
            with self.assertRaisesRegex(ValueError, "trust-local-tokenizer"):
                setup.configure(self.root, args)

    def test_wildcard_listener_and_client_name(self):
        argv = ["quickstart.py", "--home", str(self.root), "configure", "--host", "0.0.0.0",
                "--tls", "--server-name", "agent.example.org", "--model", "deepseek", "--weights", str(self.weights)]
        with (patch.object(setup.sys, "argv", argv), patch.object(setup.sys, "platform", "linux"),
              patch.object(setup, "runtime", return_value="test"), patch.object(setup, "run"),
              patch("builtins.print") as output):
            setup.main()
        config = load(self.root / "server.toml")
        self.assertEqual(config["access"]["mode"], "trusted")
        network = desktop_network(config["network"])
        self.assertEqual(network, dict(host="0.0.0.0", port=7443, server_name="agent.example.org"))
        output.assert_any_call("Client address: agent.example.org:7443")
        for invalid in ("", "agent.example.org:80", "https://agent.example.org", "x\n[test]"):
            with self.assertRaises(ValueError):
                setup.client_address(invalid)

    def test_preserve_partial_setup(self):
        server = self.root / "server.toml"
        server.write_text("# existing")
        with self.assertRaisesRegex(ValueError, "Existing profiles"):
            setup.configure(self.root, self.args("qwen"))
        self.assertEqual(server.read_text(), "# existing")
        self.assertFalse((self.root / "engine.toml").exists())

    def test_launchers_and_readiness(self):
        for role, name, binary in (("windows", "client", "client.exe"), ("engine", "engine", "inference"),
                                   ("server", "server", "server")):
            with self.subTest(role=role):
                config = self.root / f"{name}.toml"
                config.touch()
                folder = self.root / f"venv-{name}" / ("Scripts" if role == "windows" else "bin")
                folder.mkdir(parents=True)
                launcher = folder / ("skydivelight-" + binary)
                launcher.touch()
                with (patch.object(setup, "run") as run, patch.object(setup.os, "execv") as start,
                      patch.object(setup.os, "execve") as engine):
                    setup.start(self.root, role)
                    if role == "windows":
                        run.assert_called_once_with(launcher, config)
                        start.assert_not_called()
                    elif role == "engine":
                        self.assertEqual(engine.call_args.args[:2], (launcher, [str(launcher), str(config)]))
                        self.assertIn(str(folder), engine.call_args.args[2]["PATH"])
                        run.assert_not_called()
                    else:
                        start.assert_called_once_with(launcher, [str(launcher), str(config)])
                        if role == "server":
                            run.assert_called_once_with(folder / "skydivelight-doctor", role, config, "--online")
                            start.reset_mock()
                            run.side_effect = OSError("engine unavailable")
                            with self.assertRaises(OSError):
                                setup.start(self.root, role)
                            start.assert_not_called()
