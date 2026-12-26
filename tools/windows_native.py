"""Source-pinned Windows x64 binaries. No desktop permissions or global installation."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

from tools.artifacts import ReleaseAsset, download

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "client/platform/windows/capture/native"
CAPTURE = "skydivelight_capture.dll"
RTC = "datachannel.dll"
SOURCE_SHA = "4a8ab5552ad9d1f86582516a76543645b448675642567d09a94ab85da9ea31d5"
BINARY_SHA = "f4d3c47438ce91d5fec6a5336d1e8c72dce92e1ac8d4b710376ee9176d38e628"
TAG = "native-windows-x64-" + SOURCE_SHA[:12]
RELEASE = ReleaseAsset(TAG, CAPTURE, BINARY_SHA)


def fingerprint(source=SOURCE):
    digest = hashlib.sha256()
    for path in sorted(source.iterdir(), key=lambda p: p.name):
        if path.suffix in (".cpp", ".hpp", ".txt"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def capture_file(folder):
    if fingerprint() != SOURCE_SHA:
        raise ValueError("Native sources differ from the release. Run install client --build-native.")
    return RELEASE.fetch(folder)


def install_pair(dest, files):
    """Stage both files before changing the installation. Roll back on locked files."""
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for name, path in files.items():
            shutil.copyfile(path, stage / name)
        changed = []
        try:
            for name in files:
                target, backup = dest / name, stage / (name + ".previous")
                if target.exists():
                    target.replace(backup)
                changed.append((target, backup))
                (stage / name).replace(target)
        except OSError:
            for target, backup in reversed(changed):
                if backup.exists():
                    backup.replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise


def provision(home, python, native_dir, *, build, rtc_repo, rtc_tag, rtc_sha, run):
    dest = home / "native"
    dest.mkdir(exist_ok=True)
    if native_dir:
        install_pair(dest, {name: native_dir / name for name in (CAPTURE, RTC)})
        return
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if build:
            folder = home / "capture-build"
            cmake = python.parent / "cmake.exe"
            if not cmake.exists():
                cmake = python.parent / "Scripts/cmake.exe"
            run(cmake, "-S", SOURCE, "-B", folder, "-A", "x64")
            run(cmake, "--build", folder, "--config", "Release", "--target", "skydivelight_capture")
            capture = folder / "Release" / CAPTURE
        else:
            capture = capture_file(stage)
        name = f"libdatachannel-{rtc_tag}-windows-x64"
        archive = stage / "rtc.zip"
        download(f"{rtc_repo}/releases/download/{rtc_tag}/{name}.zip", archive, rtc_sha)
        with ZipFile(archive) as z:
            (stage / RTC).write_bytes(z.read(f"{name}/bin/{RTC}"))
        install_pair(dest, {CAPTURE: capture, RTC: stage / RTC})
