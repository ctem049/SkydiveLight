# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import os
import ssl
import tomllib

root = Path(SPECPATH).parents[1]
version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))["project"]["version"]
native = root / "build" / "macos"
# Some Python distributions load a rejection list alongside ssl.py on every
# SSLContext creation. Keep their trust policy intact in the frozen app.
rejections = Path(ssl.__file__).with_name("codex-rejected-cas.pem")
ssl_data = [(str(rejections), ".")] if rejections.is_file() else []
localizations = [(str(folder / "InfoPlist.strings"), folder.name)
                 for folder in (root / "deployment/macos").glob("*.lproj")]
a = Analysis([str(root / "deployment/macos/skydivelight.py")], pathex=[str(root)],
             binaries=[(str(native / name), ".") for name in ("skydivelight_native.dylib", "libdatachannel.dylib")],
             datas=ssl_data + localizations, hiddenimports=["av", "av.codec.context", "av.video.frame", "av.audio.frame"],
             excludes=["tkinter", "server", "inference", "client.platform.windows", "client.app.windows",
                       "numpy", "PIL", "cmake", "pytest"])
pyz = PYZ(a.pure)
identity = os.environ.get("SKYDIVELIGHT_SIGN_IDENTITY") or None
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="skydivelight", console=False, target_arch="arm64",
          codesign_identity=identity,
          entitlements_file=str(root / "deployment/macos/skydivelight.entitlements") if identity else None)
coll = COLLECT(exe, a.binaries, a.datas, name="skydivelight")
app = BUNDLE(coll, name="skydivelight.app", bundle_identifier="org.skydivelight.desktop",
             icon=str(native / "skydivelight.icns"), info_plist={
                 "CFBundleShortVersionString": version, "CFBundleVersion": version,
                 "CFBundleDevelopmentRegion": "en",
                 "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "15.0",
                 "NSMicrophoneUsageDescription": "skydivelight sends microphone audio to the selected speech service only during sessions you authorize.",
                 "NSScreenCaptureUsageDescription": "skydivelight shares only the window or display you select for this session.",
             })
