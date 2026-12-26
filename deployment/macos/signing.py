"""Select a Developer ID and verify a staged bundle before replacing a local build."""
from hashlib import sha1
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

APP_ID = "org.skydivelight.desktop"
PIN = ".skydivelight-identity"
IDENTITY = "SKYDIVELIGHT_SIGN_IDENTITY"
FINGERPRINT = re.compile(r"[0-9A-Fa-f]{40}")


def identities():
    report = subprocess.check_output(
        ["/usr/bin/security", "find-identity", "-v", "-p", "codesigning"], text=True)
    return {key.upper(): name for key, name in re.findall(
        r'^\s*\d+\)\s+([a-fA-F0-9]{40})\s+"(Developer ID Application: [^"]+)"\s*$', report, re.M)}


def choose(available, requested, pinned, previous):
    """Only an explicit, exact fingerprint can override an earlier signing identity."""
    if pinned is not None and not FINGERPRINT.fullmatch(pinned):
        raise ValueError(f"Invalid {PIN}. Check the saved certificate fingerprint.")
    known = {key.upper() for key in (pinned, previous) if key}
    if requested:
        matches = [key for key, name in available.items() if requested in (key, name)
                   or requested.upper() == key]
        if len(matches) != 1:
            raise ValueError(f"{IDENTITY} must match one valid Developer ID Application identity.")
        key, = matches
        if known - {key} and requested.upper() != key:
            raise ValueError(f"Changing the signer requires its full fingerprint in {IDENTITY}.")
        return key
    if len(known) > 1:
        raise ValueError(f"Installed and saved signers differ. Set {IDENTITY} to the intended fingerprint.")
    if known:
        key, = known
        if key not in available:
            raise ValueError("Previous signer unavailable. Refusing to change or downgrade the signature.")
        return key
    if len(available) > 1:
        raise ValueError(f"Multiple Developer IDs. Set {IDENTITY} to the intended fingerprint.")
    return next(iter(available), None)


def signer(app):
    """Return the leaf certificate identifier used by macOS, or None for ad hoc."""
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)
    details = subprocess.check_output(
        ["/usr/bin/codesign", "-dv", "--verbose=4", app], stderr=subprocess.STDOUT, text=True)
    ids = [line.removeprefix("Identifier=") for line in details.splitlines() if line.startswith("Identifier=")]
    if ids != [APP_ID]:
        raise ValueError("Unexpected bundle identifier.")
    if "Signature=adhoc" in details.splitlines():
        return None
    if not re.search(r"^Authority=Developer ID Application: ", details, re.M):
        raise ValueError("Unexpected signing certificate. Use a separate output directory.")
    with TemporaryDirectory() as tmp:
        subprocess.run(["/usr/bin/codesign", "-d", f"--extract-certificates={Path(tmp) / 'cert'}", app],
                       check=True)
        # security find-identity reports this identifier. codesign verifies the signature above.
        return sha1((Path(tmp) / "cert0").read_bytes(), usedforsecurity=False).hexdigest().upper()


def minimum_macos(path):
    # macholib ships with PyInstaller on macOS. Keep it out of the runtime.
    from macholib import mach_o
    from macholib.MachO import MachO

    for header in MachO(str(path)).headers:
        if mach_o.CPU_TYPE_NAMES.get(header.header.cputype) != "ARM64":
            continue
        for load, command, _ in header.commands:
            if load.cmd == mach_o.LC_BUILD_VERSION and command.platform == mach_o.PLATFORM_MACOS:
                version = command.minos
                return version >> 16, (version >> 8) & 255, version & 255
    raise ValueError(f"Missing arm64 macOS build version in {path.name}")


def check_deployment_target(bundle):
    contents = bundle / "Contents"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    version = info["LSMinimumSystemVersion"]
    target = tuple(map(int, version.split(".")))
    binaries = [contents / "MacOS" / info["CFBundleExecutable"]]
    binaries.extend(p for p in (contents / "Frameworks").rglob("*")
                    if p.suffix in (".so", ".dylib") and not p.is_symlink())
    for path in binaries:
        required = minimum_macos(path)
        if required > target + (0,) * (3 - len(target)):
            minimum = ".".join(map(str, required))
            raise ValueError(f"{path.name} requires macOS {minimum}, above the declared {version}")


def build(dist):
    dist.mkdir(parents=True, exist_ok=True)
    pin, app = dist / PIN, dist / "skydivelight.app"
    previous = signer(app) if app.exists() else None
    pinned = pin.read_text().strip() if pin.exists() else None
    identity = choose(identities(), os.getenv(IDENTITY), pinned, previous)
    if identity:
        print(f"Signing skydivelight with Developer ID …{identity[-8:]}", flush=True)
    else:
        print("Ad hoc local build. macOS may ask again for access after a rebuild.", flush=True)
    with TemporaryDirectory(prefix=".skydivelight-", dir=dist) as tmp:
        stage = Path(tmp)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--workpath", "build/macos/freeze",
                        "--distpath", stage, "deployment/macos/skydivelight.spec"],
                       env={**os.environ, IDENTITY: identity or ""}, check=True)
        bundle = stage / "skydivelight.app"
        if signer(bundle) != identity:
            raise ValueError("Unexpected signer on the new build. The old app was kept.")
        check_deployment_target(bundle)
        subprocess.run([bundle / "Contents/MacOS/skydivelight", "--self-check"], check=True)
        if identity:
            (stage / PIN).write_text(identity + "\n")
        # Defer replacement until the app, nested libraries, TLS and codecs pass.
        old = stage / "previous.app"
        if app.exists():
            app.rename(old)
        try:
            bundle.rename(app)
            if identity:
                (stage / PIN).replace(pin)
        except OSError:
            if app.exists():
                app.rename(bundle)
            if old.exists():
                old.rename(app)
            raise
    print(f"Built {app}")


if __name__ == "__main__":
    try:
        build(Path(sys.argv[1]).resolve())
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
