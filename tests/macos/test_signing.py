"""Exercise signing policy without using a keychain or building an app."""
from pathlib import Path
import plistlib
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deployment.macos import signing


A, B = "A" * 40, "B" * 40
TEAM = "Developer ID Application: Example (TEST)"
OTHER = "Developer ID Application: Other (TEAM)"


class SigningTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dist = Path(directory.name)
        self.app = self.dist / "skydivelight.app"
        self.app.mkdir()
        (self.app / "current").touch()

    @patch("deployment.macos.signing.subprocess.check_output")
    def test_discovery_only_lists_distribution_identities(self, output):
        output.return_value = f'  1) {A} "{TEAM}"\n  2) {B} "Apple Development: Other"\n'
        self.assertEqual(signing.identities(), {A: TEAM})

    def test_selection(self):
        select = signing.choose
        self.assertIsNone(select({}, None, None, None))
        self.assertEqual(select({A: TEAM}, None, None, None), A)
        both = {A: TEAM, B: OTHER}
        self.assertEqual(select(both, TEAM, None, None), A)
        self.assertEqual(select(both, None, B, None), B)
        self.assertEqual(select(both, None, None, A), A)
        self.assertEqual(select(both, B.lower(), A, A), B)

    def test_do_not_guess_or_downgrade(self):
        for keys, requested, saved, previous in (
                ({}, None, A, None), ({}, None, None, A), ({}, TEAM, None, None),
                ({A: TEAM}, None, B, None), ({A: TEAM}, TEAM, B, B), ({}, None, "bad", None),
                ({A: TEAM, B: OTHER}, None, None, None), ({A: TEAM, B: OTHER}, None, A, B),
                ({A: TEAM, B: TEAM}, TEAM, None, None)):
            with self.subTest(requested=requested, saved=saved, previous=previous), self.assertRaises(ValueError):
                signing.choose(keys, requested, saved, previous)

    @patch.object(signing.subprocess, "run")
    @patch.object(signing.subprocess, "check_output")
    def test_only_current_identifier_accepted(self, details, command):
        for identifier in (signing.APP_ID, "org.skydivelight.other", "org.example.other"):
            with self.subTest(identifier=identifier):
                details.return_value = f"Identifier={identifier}\nSignature=adhoc\n"
                if identifier == signing.APP_ID:
                    self.assertIsNone(signing.signer(self.app))
                else:
                    with self.assertRaisesRegex(ValueError, "bundle identifier"):
                        signing.signer(self.app)
                command.assert_called_with(["/usr/bin/codesign", "--verify", "--deep", "--strict", self.app],
                                           check=True)

    @patch.object(signing, "signer", return_value=None)
    @patch.object(signing, "identities", return_value={})
    def test_pinned_identity_prevents_ad_hoc_downgrade(self, identities, signer):
        pin = self.dist / signing.PIN
        pin.write_text(A)
        with patch.dict("os.environ", {signing.IDENTITY: ""}), self.assertRaisesRegex(ValueError, "downgrade"):
            signing.build(self.dist)
        self.assertEqual(pin.read_text(), A)
        self.assertTrue((self.app / "current").exists())
        pin.write_text("invalid")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            signing.build(self.dist)

    def test_reject_nested_library_above_declared_minimum(self):
        contents = self.app / "Contents"
        nested = contents / "Frameworks" / "av"
        nested.mkdir(parents=True)
        (contents / "Info.plist").write_bytes(plistlib.dumps(
            dict(LSMinimumSystemVersion="15.0", CFBundleExecutable="skydivelight")))
        (nested / "codec.so").touch()
        (contents / "Frameworks" / "libdatachannel.dylib").touch()
        with patch.object(signing, "minimum_macos", return_value=(15, 0, 0)) as minimum:
            signing.check_deployment_target(self.app)
            self.assertEqual(minimum.call_count, 3)
            for name in ("skydivelight", "codec.so", "libdatachannel.dylib"):
                minimum.side_effect = lambda p: (15, 5, 0) if p.name == name else (11, 0, 0)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    signing.check_deployment_target(self.app)

    @patch.object(signing, "check_deployment_target")
    def test_only_verified_bundle_updates_pin(self, check_target):
        def command(args, **kwargs):
            if "--distpath" in args:
                (args[args.index("--distpath")+1] / "skydivelight.app").mkdir()
        pin = self.dist / signing.PIN
        pin.write_text(A)
        with patch.dict("os.environ", {signing.IDENTITY: B}), patch.object(signing, "identities", return_value={B: OTHER}), \
                patch.object(signing.subprocess, "run", side_effect=command), \
                patch.object(signing, "signer", side_effect=[A, None, A, B]):
            with self.assertRaises(ValueError):
                signing.build(self.dist)
            self.assertEqual(pin.read_text(), A)
            self.assertTrue((self.app / "current").exists())
            signing.build(self.dist)
            check_target.assert_called_once()
            self.assertEqual(pin.read_text().strip(), B)
            self.assertFalse((self.app / "current").exists())
