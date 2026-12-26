"""No account, GPU, capture permission or global environment is required."""
from contextlib import redirect_stdout
import hashlib
from io import BytesIO, StringIO
import os
from pathlib import Path
from subprocess import CompletedProcess
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from zipfile import ZipFile

import sky
from tools import artifacts, install, preflight, runtime_native, windows_native as win


class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SKYDIVELIGHT_HOME=str(self.root)))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def test_doctor_is_available_before_install(self):
        with patch("tools.preflight.checks", return_value=[preflight.Check("FAIL", "no GPU")]):
            self.assertEqual(1, sky.main(["doctor", "server", "--preflight"]))
        self.assertIn("no GPU", self.output.getvalue())
        self.assertEqual([], list(self.root.iterdir()))

    def test_standard_install_skips_host_compilers(self):
        with (patch("tools.install.sys.platform", "linux"),
              patch("tools.install.platform.machine", return_value="x86_64"),
              patch("tools.daily_image.build") as image,
              patch("tools.quickstart.environment", return_value=Path("python")),
              patch("tools.runtime_native.install") as provision,
              patch("tools.runtime_native.build_rtc") as compile_rtc):
            install.install(["server", "--daily-image"])
        image.assert_called_once()
        compile_rtc.assert_not_called()
        provision.assert_called_once_with(self.root.resolve(), Path("python"), host_build=False)

    def test_separate_roles_never_invoke_docker(self):
        with (patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"),
              patch("tools.daily_image.build") as image,
              patch("tools.quickstart.environment", return_value=Path("python")),
              patch("tools.runtime_native.install") as provision,
              patch("subprocess.run") as proc):
            for role in ("harness", "client", "asr"):
                install.install([role])
            image.assert_not_called()
            proc.assert_called_once()
            self.assertEqual(proc.call_args.args[0], (Path("python"), "-c", "import vllm; print(vllm.__version__)"))
            self.assertEqual(provision.call_count, 2)
            self.assertTrue(provision.call_args.kwargs["client"])

    def test_harness_probe_has_no_engine_or_device_checks(self):
        with (patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"),
              patch.object(preflight, "command", return_value=(True, "")) as run,
              patch("platform.libc_ver", return_value=("glibc", "2.35"))):
            self.assertEqual(0, sky.main(["doctor", "harness", "--preflight"]))
            self.assertNotIn("nvidia-smi", str(run.call_args_list))
            self.assertNotIn("docker", str(run.call_args_list))

    def test_windows_plan(self):
        with patch.object(sys, "platform", "win32"):
            install.install(["client", "--dry-run"])
            self.assertNotIn("cmake", self.output.getvalue())
            self.assertIn(win.TAG, self.output.getvalue())
            install.install(["client", "--build-native", "--dry-run"])
            self.assertIn("cmake", self.output.getvalue())
        self.assertEqual([], list(self.root.iterdir()))

    def test_native_engine_and_asr_check_only_the_host(self):
        with (patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"),
              patch.object(preflight, "linux_requirements", return_value=[]),
              patch.object(preflight, "gpu_checks", return_value=[]) as check):
            for args in (["server", "--native-engine"], ["asr"]):
                self.assertEqual(0, sky.main(["doctor", *args, "--preflight"]))
                check.assert_called_with(1, False)

    def test_engine_is_the_only_deployment_image(self):
        root = Path(__file__).resolve().parents[2]
        recipe = (root / "Dockerfile").read_text(encoding="utf8")
        self.assertIn(" AS engine", recipe)
        self.assertNotIn(" AS speech", recipe)
        self.assertNotIn(" AS server", recipe)
        self.assertFalse((root / "tools" / "native.Dockerfile").exists())

    def test_driver_failure_is_distinct_from_no_docker(self):
        with patch.object(preflight, "command", side_effect=[(False, "Driver/library version mismatch"),
                                                           (False, "")]):
            checks = list(preflight.gpu_checks(1, True))
        self.assertEqual([c.status for c in checks], ["FAIL", "FAIL"])
        self.assertIn("NVML", checks[0].message)
        self.assertIn("Docker", checks[1].message)

    def test_gpu_selection_and_low_memory(self):
        text = "0, GPU-A, 1024, 990\n1, GPU-B, 1024, 16"
        for selector in ("1", "GPU-B"):
            checks = list(preflight.gpu_report(text, selector, 2))
            self.assertEqual([x.status for x in checks], ["FAIL", "WARN"])
        for selector in ("2", "-1", "0,GPU-A", ""):
            self.assertEqual(next(preflight.gpu_report(text, selector, 1)).status, "FAIL")

    def test_missing_container_image_not_a_pass(self):
        with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
              patch.object(preflight, "command", side_effect=[(True, "0, GPU-A, 1024, 990"), (True, "daemon"),
                                                              (True, "buildx"), (False, ""), (False, "")]) as probe):
            checks = list(preflight.gpu_checks(1, True))
        self.assertEqual(checks[-1].status, "WARN")
        self.assertFalse(any("pull" in args.args for args in probe.call_args_list))

    def test_incomplete_install_preserves_old_pair(self):
        dest = self.root / "native"
        dest.mkdir()
        (dest / "codex").write_text("old")
        package = self.root / "rtc.zip"
        with ZipFile(package, "w") as z:
            for name in (runtime_native.RTC, "BUILD.txt", "THIRD_PARTY_NOTICES.txt"):
                z.writestr(name, b"test")
        with (patch.object(runtime_native, "arch", return_value="x64"),
              patch.object(artifacts.ReleaseAsset, "fetch", return_value=package),
              patch("tools.quickstart.run", side_effect=ValueError("ABI"))):
            with self.assertRaisesRegex(ValueError, "ABI"):
                runtime_native.install(self.root, Path("python"))
        self.assertEqual((dest / "codex").read_text(), "old")
        self.assertEqual(list(dest.iterdir()), [dest / "codex"])

    def test_existing_native_install_skips_builder(self):
        (self.root / "native").mkdir()
        for name in ("codex", runtime_native.RTC):
            (self.root / "native" / name).touch()
        with (patch.object(runtime_native, "fetch_rtc") as fetch,
              patch.object(runtime_native, "fetch_codex") as cli,
              patch.object(runtime_native, "check_codex") as check,
              patch("tools.quickstart.run") as symbols):
            runtime_native.install(self.root, Path("python"))
            fetch.assert_not_called()
            cli.assert_not_called()
            check.assert_called_once()
            symbols.assert_called_once()

    def test_x11_never_installs_codex(self):
        with (patch.object(runtime_native, "fetch_codex") as cli,
              patch.object(runtime_native, "build_rtc",
                           side_effect=lambda d: (d / runtime_native.RTC).write_bytes(b"so")),
              patch("tools.quickstart.run")):
            runtime_native.install(self.root, Path("python"), client=True, host_build=True)
        cli.assert_not_called()
        self.assertEqual((self.root / "native" / runtime_native.RTC).read_bytes(), b"so")

    def test_codex_requires_only_the_pinned_regular_member(self):
        for kind in (tarfile.SYMTYPE, tarfile.REGTYPE):
            buf = BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as z:
                other = tarfile.TarInfo("other-file")
                z.addfile(other)
                entry = tarfile.TarInfo("package/vendor/x86_64-unknown-linux-musl/bin/codex")
                entry.type = kind
                entry.size = 3 if kind == tarfile.REGTYPE else 0
                entry.linkname = "other-file" if kind == tarfile.SYMTYPE else ""
                z.addfile(entry, BytesIO(b"cli"))
            digest = hashlib.sha512(buf.getvalue()).hexdigest()
            with (patch.object(runtime_native, "arch", return_value="x64"),
                  patch.dict(runtime_native.CODEX_SHA512, x64=digest),
                  patch.object(artifacts, "urlopen", return_value=BytesIO(buf.getvalue()))):
                if kind == tarfile.SYMTYPE:
                    with self.assertRaisesRegex(ValueError, "regular Codex"):
                        runtime_native.fetch_codex(self.root)
                else:
                    self.assertEqual(runtime_native.fetch_codex(self.root).read_bytes(), b"cli")
                self.assertFalse((self.root / "other-file").exists())

    def test_codex_digest_failure_precedes_extraction(self):
        with (patch.object(runtime_native, "arch", return_value="x64"),
              patch.object(artifacts, "urlopen", return_value=BytesIO(b"corrupt")),
              self.assertRaisesRegex(ValueError, "SHA512")):
            runtime_native.fetch_codex(self.root)
        self.assertFalse((self.root / "codex").exists())

    def test_bad_local_linux_binary_rejected(self):
        asset = runtime_native.RTC_RELEASE
        local = self.root / "dist" / asset.tag / asset.name
        local.parent.mkdir(parents=True)
        local.write_bytes(b"corrupt file")
        with (patch.object(artifacts, "ROOT", self.root), patch.object(runtime_native, "arch", return_value="x64"),
              self.assertRaisesRegex(ValueError, "SHA256")):
            runtime_native.requirements(self.root)


class WindowsRelease(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(artifacts, "ROOT", self.root))

    def test_release_matches_sources(self):
        self.assertEqual(win.fingerprint(), win.SOURCE_SHA)
        self.assertTrue(win.RELEASE.url.endswith("/" + win.TAG + "/" + win.CAPTURE))

    def test_source_change_requires_explicit_rebuild(self):
        with patch.object(win, "fingerprint", return_value="different"), patch.object(artifacts, "download") as get:
            with self.assertRaisesRegex(ValueError, "build-native"):
                win.capture_file(self.root)
            get.assert_not_called()

    def test_forged_local_artifact_rejected_without_network(self):
        path = self.root / "dist" / win.TAG / win.CAPTURE
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not authentic")
        with patch.object(artifacts, "ROOT", self.root), patch.object(artifacts, "download") as get:
            with self.assertRaisesRegex(ValueError, "SHA256"):
                win.capture_file(self.root)
            get.assert_not_called()

    def test_public_download_must_match(self):
        with patch.object(artifacts, "urlopen", return_value=BytesIO(b"not the release")):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                win.RELEASE.fetch(self.root)

    def test_private_release_uses_gh_and_checks_bytes(self):
        def authenticated(cmd, **kw):
            self.assertIn(win.TAG, cmd)
            self.assertIn(artifacts.REPO, cmd)
            self.assertEqual(kw["env"]["GH_PROMPT_DISABLED"], "1")
            (self.root / win.CAPTURE).write_bytes(b"release")
            return CompletedProcess(cmd, 0)
        missing = HTTPError(win.RELEASE.url, 404, "private", {}, None)
        with (patch.object(artifacts, "urlopen", side_effect=missing), patch("shutil.which", return_value="gh"),
              patch("subprocess.run", side_effect=authenticated)):
            artifacts.ReleaseAsset(win.TAG, win.CAPTURE, hashlib.sha256(b"release").hexdigest()).fetch(self.root)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                win.RELEASE.fetch(self.root)

    def test_locked_second_library_rolls_back_capture(self):
        dest = self.root / "native"
        dest.mkdir()
        files = {name: self.root / name for name in (win.CAPTURE, win.RTC)}
        for name, path in files.items():
            path.write_bytes(b"new")
            (dest / name).write_bytes(b"old")
        replace = Path.replace
        def fail_one(path, target):
            if path == dest / win.RTC:
                raise PermissionError("locked RTC")
            return replace(path, target)
        with patch.object(Path, "replace", fail_one), self.assertRaises(PermissionError):
            win.install_pair(dest, files)
        for name in files:
            self.assertEqual((dest / name).read_bytes(), b"old")

    def test_failed_tls_never_disables_verification(self):
        asset = runtime_native.RTC_RELEASE
        with (patch.object(artifacts, "urlopen", side_effect=URLError("TLS")) as request,
              patch.object(artifacts.time, "sleep"), patch("shutil.which", return_value=None),
              self.assertRaisesRegex(ValueError, "Check TLS")):
            asset.fetch(self.root)
        self.assertTrue(request.called)
        self.assertTrue(all("context" not in call.kwargs for call in request.call_args_list))
        self.assertFalse((self.root / asset.name).exists())

    def test_incomplete_download_never_replaces_file(self):
        dest = self.root / "download"
        dest.write_bytes(b"old")
        with (patch.object(artifacts, "urlopen", return_value=BytesIO(b"partial")),
              self.assertRaisesRegex(ValueError, "SHA256")):
            artifacts.download(win.RELEASE.url, dest, win.BINARY_SHA)
        self.assertEqual(dest.read_bytes(), b"old")
