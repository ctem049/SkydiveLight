"""Keep both Quick Starts and deployment guides executable without granting device access."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import shlex
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from skydivelight import cli
from skydivelight.settings import DAILY_VERSION
from tools.install import install
from tools.preflight import parse as parse_preflight


ROOT = Path(__file__).resolve().parents[2]


class Commands(unittest.TestCase):
    def test_quick_start_gpu_assignments_match_the_harness(self):
        commands = cli.parser()
        for name in ("README.md", "README.zh-CN.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            quick = text.split('<a id="self-host">')[1].split('<a id="clients">')[0]
            self.assertIn("sky.py install server --daily-image", quick)
            self.assertIn("sky.py install asr", quick)
            models = []
            recommended = re.sub(r"<details>.*?</details>", "", quick, flags=re.S)
            alternatives = []
            for block in re.findall(r"```bash\n(.*?)```", recommended, re.S):
                if "sky.py serve " not in block:
                    continue
                fetch, serve, *background, speech, harness = [shlex.split(line) for line in block.splitlines()]
                vision_ids = serve[0].removeprefix("CUDA_VISIBLE_DEVICES=").split(",")
                speech_ids = speech[0].removeprefix("CUDA_VISIBLE_DEVICES=").split(",")
                remote_speech = "--host" in speech
                if remote_speech:
                    self.assertEqual(speech[speech.index("--host") + 1], "ASR_IP")
                else:
                    self.assertTrue(set(vision_ids).isdisjoint(speech_ids))
                self.assertEqual(len(speech_ids), 1)
                engine = cli.config(commands.parse_args([*serve[3:], "--print-config"]))
                flags = [t.replace("SERVER_IP", "desktop.invalid").replace("ASR_IP", "speech.invalid")
                         for t in harness[2:]]
                host = cli.config(commands.parse_args([*flags, "--print-config"]))
                self.assertEqual(engine["model"]["version"], DAILY_VERSION)
                self.assertEqual(engine["sampling"]["thinking"], 512)
                self.assertEqual(engine["engine"]["graph_policy"], "auto")
                self.assertEqual(host["foreground"]["version"], DAILY_VERSION)
                model = engine["model"]["adapter"]
                models.append(model)
                self.assertEqual(fetch[3], model)
                self.assertEqual(Path(engine["model"]["weights"]), Path(fetch[-1]).resolve())
                self.assertEqual(host["server"]["model"], model.upper())
                self.assertEqual(host["foreground"]["url"], engine["service"]["url"])
                self.assertEqual(host["cli"]["context_window"], 1048576)
                self.assertEqual(engine["engine"]["max_model_len"], 1048576)
                self.assertTrue(host["server"]["allow_input"])
                self.assertEqual(host["server"]["language"], "zh" if "zh-CN" in name else "en")
                self.assertEqual(host["memory"]["threshold"], 393216)
                self.assertEqual(remote_speech, model == "deepseek")
                self.assertEqual(len(background), 1)
                other = background[0]
                other_ids = other[0].removeprefix("CUDA_VISIBLE_DEVICES=").split(",")
                self.assertTrue(set(other_ids).isdisjoint(vision_ids))
                if not remote_speech:
                    self.assertTrue(set(other_ids).isdisjoint(speech_ids))
                back = cli.config(commands.parse_args([*other[3:], "--print-config"]))
                self.assertEqual(back["engine"], engine["engine"])
                self.assertEqual(back["model"], engine["model"])
                self.assertEqual(len(set(other_ids)), len(other_ids))
                self.assertEqual(len(other_ids), back["engine"]["tp"])
                self.assertEqual(back["service"]["url"], host["background"]["url"])
                self.assertNotEqual(host["foreground"]["url"], host["background"]["url"])
                self.assertEqual(host["background"]["url"], "tcp://127.0.0.1:9001")
                self.assertEqual(host["background"]["version"], DAILY_VERSION)
                shared_args = flags.copy()
                index = shared_args.index("--background")
                shared_args[index + 1] = "shared"
                # Each copyable alternative must preserve the original GPU, ASR,
                # language and input settings, changing only its stated option.
                shared_command = harness.copy()
                shared_command[shared_command.index("--background") + 1] = "shared"
                alternatives.append(shared_command)
                alternatives.extend(cmd + ["--preset", "simple"] for cmd in (serve, other, harness))
                implicit = flags[:index] + flags[index + 2:]
                for preset in ("daily", "simple"):
                    shared = cli.config(commands.parse_args(
                        [*shared_args, "--print-config", "--preset", preset]))
                    self.assertEqual(shared["background"], shared["foreground"])
                    self.assertEqual(shared, cli.config(commands.parse_args(
                        [*implicit, "--print-config", "--preset", preset])))
                    self.assertEqual(shared["memory"]["threshold"], 393216 if preset == "daily" else 49152)
                for cmd in (serve[3:], flags, *(line[3:] for line in background)):
                    simple = cli.config(commands.parse_args([*cmd, "--print-config", "--preset", "simple"]))
                    if "engine" in simple:
                        self.assertEqual(simple["engine"]["max_model_len"], 131072)
                        self.assertNotIn("speculative", simple["engine"])
                        self.assertNotIn("graph_policy", simple["engine"])
                    else:
                        self.assertEqual(simple["cli"]["context_window"], 131072)
                        self.assertEqual(simple["memory"]["threshold"], 49152)
                self.assertEqual(engine["engine"]["tp"], len(set(vision_ids)))
                self.assertEqual(len(vision_ids), 4 if model == "deepseek" else 1)
                asr_args = [t.replace("ASR_IP", "speech.invalid") for t in speech[3:]]
                asr = cli.config(commands.parse_args([*asr_args, "--print-config"]))
                self.assertEqual(host["asr"]["url"], asr["listen"])
            self.assertEqual(models, ["deepseek", "qwen"])
            examples = [shlex.split(line)
                        for section in re.findall(r"<details>(.*?)</details>", quick, re.S)
                        for block in re.findall(r"```bash\n(.*?)```", section, re.S)
                        for line in block.splitlines() if "sky.py" in line]
            self.assertCountEqual(examples, alternatives)

    def test_bilingual_instructions(self):
        commands = cli.parser()
        folder = Path(self.enterContext(TemporaryDirectory()))
        config = folder / "harness.toml"
        for stem in ("README", "docs/deployment"):
            for language in ("", ".zh-CN"):
                path = ROOT / (stem + language + ".md")
                content = path.read_text(encoding="utf-8")
                if stem == "docs/deployment":
                    snippet, = re.findall(r"```toml\n(.*?)```", content, re.S)
                    config.write_text(snippet, encoding="utf8")
                count = 0
                for block in re.findall(r"```(?:bash|powershell)\n(.*?)```", content, re.S):
                    for line in block.splitlines():
                        tokens = shlex.split(line)
                        if "sky.py" not in tokens:
                            continue
                        args = tokens[tokens.index("sky.py") + 1:]
                        args = [s.replace("SERVER_IP", "desktop.invalid").replace("ENGINE_IP", "engine.invalid")
                                .replace("ASR_IP", "speech.invalid").replace("$HOME", "/home/sky")
                                for s in args]
                        with self.subTest(path=path.name, line=line), redirect_stdout(StringIO()):
                            if args[0] == "doctor" and "--preflight" in args:
                                self.assertTrue(parse_preflight(args[1:]).preflight)
                            elif args[0] == "install":
                                platform = "darwin" if "--openssl" in args else "win32" if tokens[0] == "py" else "linux"
                                with patch("tools.install.sys.platform", platform):
                                    install([*args[1:], "--dry-run"])
                            elif args[0] == "download":
                                cli.run(commands.parse_args([*args, "--dry-run"]))
                            else:
                                if "--config" in args:
                                    idx = args.index("--config") + 1
                                    self.assertEqual(args[idx], "harness.toml")
                                    args[idx] = str(config)
                                cfg = cli.config(commands.parse_args([*args, "--print-config"]))
                                if "--config" in args:
                                    port = 7555 if "--port" in args else 7444
                                    self.assertEqual(cfg["network"]["url"], f"skydivelight://127.0.0.1:{port}")
                                    self.assertEqual(cfg["background"], cfg["foreground"])
                                self.assertTrue(cfg)
                            count += 1
                self.assertGreaterEqual(count, 13 if stem == "README" else 24)
