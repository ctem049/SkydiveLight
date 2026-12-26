"""Synthetic Hub snapshots and Docker command generation. No Hub or Docker calls."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from skydivelight import cli, models
from tools import daily_image


class Snapshots(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.repo = self.root / "hub" / "models--org--model"
        self.snapshot = self.repo / "snapshots" / "abc"
        self.snapshot.mkdir(parents=True)
        (self.repo / "blobs").mkdir()
        (self.snapshot / "config.json").write_text("{}")
        self.fetch = Mock(return_value=str(self.snapshot))
        hub = SimpleNamespace(snapshot_download=self.fetch)
        self.enterContext(patch.dict(sys.modules, huggingface_hub=hub))

    def download(self, *args):
        with redirect_stdout(StringIO()) as output:
            models.download(cli.parser().parse_args(["download", *args]))
        return output.getvalue().strip()

    def test_incomplete_local_weights_fail_offline_doctor_before_runtime_probe(self):
        (self.snapshot / "model-00002-of-00003.safetensors").write_bytes(b"partial")
        with patch("deployment.doctor.check") as probe:
            for role in ("asr", "engine"):
                args = cli.parser().parse_args(["doctor", role, str(self.snapshot)])
                if role == "engine":
                    args.lease_file = self.root / "lease"
                    args.lease_file.write_text("synthetic")
                    args.lease_file.chmod(0o600)
                with self.subTest(role=role), self.assertRaisesRegex(ValueError, "1 of 3"):
                    cli.run(args)
            probe.assert_not_called()

    def test_incomplete_offline_snapshot_without_index(self):
        (self.snapshot / "model-00001-of-00002.safetensors").write_bytes(b"first")
        for alias, (repo, revision) in models.PINS.items():
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "1 of 2"):
                self.download(alias, "--offline")
            self.fetch.assert_called_with(repo_id=repo, revision=revision, local_files_only=True)
        (self.snapshot / "model-00002-of-00002.safetensors").write_bytes(b"second")
        self.assertEqual(self.download("qwen", "--offline"), str(self.snapshot))

    def test_index_requires_all_distinct_files_for_hub_and_local_reuse(self):
        index = self.snapshot / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"a": "one.safetensors",
                                                     "b": "one.safetensors", "c": "two.safetensors"}}))
        (self.snapshot / "one.safetensors").write_bytes(b"one")
        for source in ("deepseek", str(self.snapshot)):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "two.safetensors"):
                self.download(source)
        (self.snapshot / "two.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "two.safetensors"):
            self.download("deepseek")
        (self.snapshot / "two.safetensors").write_bytes(b"two")
        self.assertEqual(self.download(str(self.snapshot)), str(self.snapshot))
        self.assertEqual(self.download("deepseek"), str(self.snapshot))

    def test_local_weights_are_not_tied_to_a_tokenizer_or_single_format(self):
        for filename in ("model.safetensors", "pytorch_model.bin", "model.gguf"):
            with self.subTest(filename=filename):
                file = self.snapshot / filename
                file.write_bytes(b"weights")
                self.assertEqual(self.download(str(self.snapshot)), str(self.snapshot))
                file.unlink()
        self.fetch.assert_not_called()

    def test_index_can_identify_nonstandard_weight_files_in_subdirectories(self):
        (self.snapshot / "shards").mkdir()
        (self.snapshot / "shards" / "one.tensor").write_bytes(b"one")
        (self.snapshot / "custom.index.json").write_text(
            json.dumps({"weight_map": {"a": "shards/one.tensor"}}))
        self.assertEqual(self.download(str(self.snapshot)), str(self.snapshot))

    def test_reject_missing_config_empty_directory_and_invalid_index(self):
        with self.assertRaisesRegex(ValueError, "no model weights"):
            self.download(str(self.snapshot))
        (self.snapshot / "pytorch_model.bin").write_bytes(b"weights")
        index = self.snapshot / "pytorch_model.bin.index.json"
        for content in ({}, {"weight_map": {"a": "../unrelated.bin"}}):
            index.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError, "index.json"):
                self.download("asr")
        (self.snapshot / "config.json").unlink()
        with self.assertRaisesRegex(ValueError, "config.json"):
            self.download("asr")

    def command(self, *args):
        with patch.object(daily_image, "private_dir"):
            return daily_image.command([*args, "--daily-image"], uid=1, gid=1,
                                       devices="0", directory=self.root / "state")

    def test_daily_shared_memory_is_configurable(self):
        with patch.dict(os.environ, SKYDIVELIGHT_SHM_SIZE="64g"):
            args = self.command("serve", str(self.snapshot))
            self.assertEqual(args[args.index("--shm-size") + 1], "64g")
        with patch.dict(os.environ, SKYDIVELIGHT_SHM_SIZE="0"):
            with self.assertRaisesRegex(ValueError, "SKYDIVELIGHT_SHM_SIZE"):
                self.command("serve", str(self.snapshot))

    def test_mount_uses_only_the_model_repository_for_direct_and_linked_snapshots(self):
        self.enterContext(chdir(self.root))
        alias = self.root / "qwen"
        if os.name == "posix":
            alias.symlink_to(self.snapshot, target_is_directory=True)
            (self.repo / "blobs" / "one").write_bytes(b"one")
            (self.snapshot / "model.safetensors").symlink_to("../../blobs/one")
            self.assertEqual(self.download("qwen"), str(self.snapshot))
        else:
            # No elevated symbolic link privileges are needed for Windows unit tests.
            alias.mkdir()
            resolve = Path.resolve
            self.enterContext(patch.object(Path, "resolve", lambda p: self.snapshot if p == alias else resolve(p)))
        for prefix, tail in ((["serve"], ["--model", "qwen", "qwen"]),
                             (["doctor", "engine"], ["qwen", "--model", "qwen"]),
                             (["serve"], [str(self.snapshot)])):
            with self.subTest(prefix=prefix, tail=tail):
                cmd = self.command(*prefix, *tail)
                self.assertIn(f"type=bind,src={self.repo},dst={self.repo},readonly", cmd)
                actual = cli.parser().parse_args(cmd[cmd.index(daily_image.IMAGE) + 1:])
                self.assertEqual(actual.weights, self.snapshot)
                self.assertEqual(actual.model, "qwen" if "--model" in tail else None)

    def test_docker_uses_the_same_toml_as_the_host_preview(self):
        path = self.root / "engine.toml"
        path.write_text('[model]\nadapter="deepseek"\nweights="hub/models--org--model/snapshots/abc"\n'
                        '[service]\nport=9200\n[engine]\ntp=2\n')
        for command in (["serve"], ["doctor", "engine"]):
            run = self.command(*command, "--config", str(path), "--tp", "4")
            self.assertIn(f"type=bind,src={path},dst={path},readonly", run)
            self.assertNotIn(f"type=bind,src={self.root},dst={self.root},readonly", run)
            self.assertIn(f"type=bind,src={self.repo},dst={self.repo},readonly", run)
            cfg = cli.config(cli.parser().parse_args([*run[run.index(daily_image.IMAGE) + 1:], "--print-config"]))
            self.assertEqual(cfg["engine"]["tp"], 4)
            self.assertEqual(cfg["engine"]["speculative"], "dspark")
            self.assertEqual(cfg["service"]["url"], "tcp://127.0.0.1:9200")

    def test_regular_model_directory_does_not_expose_its_parent(self):
        directory = self.root / "models"
        directory.mkdir()
        cmd = self.command("serve", str(directory))
        self.assertIn(f"type=bind,src={directory},dst={directory},readonly", cmd)
        self.assertNotIn(f"type=bind,src={self.root},dst={self.root},readonly", cmd)
