"""Synthetic deployment identities only. No live model, device or external services."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from deployment import doctor
from deployment.addresses import load
from deployment.server import engine_target
from deployment.engine import options
from inference.ipc.identity import Target
from inference.ipc.serve import serve
from inference.models import Model
from inference.vllm_backend.engine import engine_options
from shared.protocol.preferences import DEFAULT_LANGUAGE
from tools.release_check import audit, check_example, errors, templates


ROOT = Path(__file__).resolve().parents[2]


class SiteConfig(unittest.TestCase):
    def test_documentation_requires_a_reachable_language_switch(self):
        names = {"docs/setup.md", "docs/setup.zh-CN.md"}
        links = "[English](setup.md) · [简体中文](setup.zh-CN.md)".encode()
        for name in names:
            self.assertEqual(list(errors(name, links, examples=set(), tracked=names)), [])
            self.assertTrue(list(errors(name, b"[English](setup.md)", examples=set(), tracked=names)))
            self.assertTrue(list(errors(name, links, examples=set(), tracked={name})))

    def test_all_public_examples_use_synthetic_endpoints_and_empty_pins(self):
        for path in templates():
            with self.subTest(path=path):
                raw = tomllib.loads((ROOT / path).read_text("utf8"))
                if "client" in raw:
                    self.assertNotIn("language", raw["client"])
                    self.assertEqual(DEFAULT_LANGUAGE, "en")
                if "server" in raw:
                    self.assertEqual(raw["server"]["language"], "en")
                self.assertEqual(list(check_example(raw)), [])
                if "service" in raw:
                    missing = "lease" if "lease" in raw["service"] else "version"
                    with self.assertRaisesRegex(ValueError, missing):
                        options(raw)
                for name in ("foreground", "background"):
                    if name in raw:
                        missing = "lease" if "lease" in raw[name] else "version"
                        with self.assertRaisesRegex(ValueError, missing):
                            engine_target(raw[name], Model.QWEN)

    def test_site_profiles_are_relative_to_the_local_config(self):
        for alias, expected in (
            ("qwen", (2, 1, "mtp")),
            ("deepseek", (1, 4, "dspark")),
        ):
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as folder:
                cfg = Path(folder) / "engine.toml"
                cfg.write_text('[service]\nsocket="run/engine.sock"\nlease="ephemeral"\n'
                               f'[model]\nadapter="{alias}"\nweights="weights"\n'
                               'version="test-version"\nprofile="machine.json"\n', encoding="utf8")
                cfg.with_name("machine.json").write_text(json.dumps(dict(zip(("ranks", "tp", "speculative"), expected))), encoding="utf8")
                config = load(cfg)
                parsed = options(config)
                self.assertEqual(parsed["path"], Path(folder).resolve() / "run/engine.sock")
                params = parsed["options"]
                self.assertEqual((params["ranks"], params["tp"], params["speculative"]), expected)
                self.assertFalse(params.get("trust_local_tokenizer"))
                config["engine"] = {"tp": 1}
                with self.assertRaisesRegex(ValueError, "either"):
                    options(config)

    def test_only_explicit_boolean_enables_model_code(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "tokenization_qwen4.py").touch()
            for invalid in ("false", "true", 1, 0, None):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    engine_options(Model.QWEN, directory, trust_local_tokenizer=invalid)
            for allowed in (True, False):
                opts = engine_options(Model.QWEN, directory, trust_local_tokenizer=allowed)
                self.assertIs(opts.get("trust_remote_code", False), allowed)

    def test_doctor_does_not_echo_invalid_site_values(self):
        out = io.StringIO()
        with patch("sys.argv", ["doctor", "engine", "local.toml"]), contextlib.redirect_stdout(out):
            with patch.object(doctor, "load", side_effect=ValueError("site-only-secret")):
                with self.assertRaises(SystemExit) as stopped:
                    doctor.main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertNotIn("site-only-secret", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["error"], "ValueError")


class InferenceIdentity(unittest.IsolatedAsyncioTestCase):
    async def test_sample_values_fail_before_loading_the_model(self):
        for lease, version in [("replace-locally", "test"), ("", "test"), ("test", " "),
                               ("REPLACE_WITH_LOCAL_LEASE", "test"), ("test", "replace-locally")]:
            with self.assertRaisesRegex(ValueError, "configure"):
                Target(Path("test.sock"), lease, Model.QWEN.value, version, 0)
            with self.assertRaisesRegex(ValueError, "configure"):
                await serve(Model.QWEN, Path("."), version, lease, {},
                            path=Path("test.sock"), loader=lambda *a, **k: self.fail("loaded"))


class ReleaseChecks(unittest.TestCase):
    def test_private_paths_and_credentialed_examples_are_rejected(self):
        for name in ("service.env.local", "private/run.ps1", "capture.jsonl", "device.pem",
                     "benchmarks/probe.py", "shared/review/web.py", "shared/telemetry/__init__.py",
                     "deployment/examples/office.toml", "keys/.env.test", "engine.local.json"):
            self.assertTrue(list(errors(name, b"", examples=set())), name)
        for field, value in (("lease", "test"), ("version", "site-build"),
                             ("host", "office.example.org"), ("url", "tls://example.org:1"),
                             ("trust_local_tokenizer", True)):
            self.assertTrue(list(check_example({"model": {field: value}})))
        for value in (b"tls://" + b"user:pass@localhost:3", b"tcp://" + b"user:pass@localhost:3", b"192." + b"168.12.34"):
            self.assertTrue(list(errors("guide.md", value, examples=set())))

    def test_untracked_package_member_and_stale_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("skydivelight", "skydivelight_inference"):
                with ZipFile(root / f"{name}-test.whl", "w") as wheel:
                    wheel.writestr(f"{name}.dist-info/licenses/LICENSE", "")
                    if name == "skydivelight":
                        for path in templates():
                            wheel.writestr(path, (ROOT / path).read_bytes())
                        wheel.writestr("deployment/site.py", b"")
                        wheel.writestr("deployment/doctor.py", b"")
            with patch("tools.release_check.subprocess.check_output",
                       return_value="\0".join([*templates(), "deployment/doctor.py", "transport/link.py"]).encode()):
                problems = list(audit(root))
            self.assertIn("desktop wheel missing transport/link.py", problems)
            self.assertEqual(sum("unexpected or stale" in x for x in problems), 2)
            self.assertEqual(len(problems), 3)
