"""Install the Linux Harness tools and the RTC library shared by the X11 client."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
from zipfile import ZipFile

from tools import quickstart as setup
from tools.artifacts import ReleaseAsset, download, verify

CODEX_VERSION = "0.150.1"
# Integrity values from @openai/codex, for the official Linux platform packages.
CODEX_SHA512 = {
    "x64": ("07706ee4c17f1bda8585b48caddc99cfda1c9275cea38e439ce756ad11096b15"
            "938e2b943b5a20a03474fedb5d736f4944591b6d7b37682f9377cbc8c775f4a0"),
    "arm64": ("534058e540ec0b2d6ea7f3b66331ad56d0db72e98d7ab572655571e793d6f601"
              "90b0538bd2eb4ec812621bf522a1c1405e2c7c24dbcd27160c46dd89c741492a"),
}
RTC = "libdatachannel.so"
RTC_RELEASE = ReleaseAsset("native-linux-x64-rtc-0.25.0-767b0e8de69e",
                           "libdatachannel-0.25.0-linux-x86_64.zip",
                           "30420982ea3e484624209edbd42da4bbe23594e50b51e67f3d05b617e1663a7e")
RTC_SOURCE_SHA = "237bef682765b9cdc455b705618e2bae9468bb68673ce5c4b1c510dad978beff"


def arch():
    name = platform.machine().lower()
    return {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(name, name)


def use_source(host_build):
    return host_build or arch() != "x64"


def plan(root, *, host_build=False, client=False):
    parts = []
    if not client:
        mode = "installed" if (root / "native/codex").is_file() else "official Linux archive"
        parts.append(f"Codex {CODEX_VERSION} ({mode})")
    rtc = "source" if use_source(host_build) else RTC_RELEASE.tag
    parts.append("RTC (" + ("installed" if (root / "native" / RTC).is_file() else rtc) + ")")
    return ", ".join(parts)


def requirements(root, *, host_build=False, client=False):
    if not client and not (root / "native/codex").is_file() and arch() not in CODEX_SHA512:
        raise ValueError("No pinned Codex Linux package for this CPU. Provide native/codex at the expected version.")
    if (root / "native" / RTC).is_file():
        return
    if use_source(host_build):
        tools = ["cmake", os.environ.get("CXX", "c++")]
        missing = [tool for tool in tools if not shutil.which(tool)]
        if missing:
            raise ValueError("Missing RTC build tools: " + ", ".join(missing) +
                             ". Install cmake, build-essential, libssl-dev and pkg-config.")
    elif RTC_RELEASE.local.is_file():
        verify(RTC_RELEASE.local, RTC_RELEASE.sha256)


def fetch_codex(stage):
    cpu = arch()
    archive = stage / f"codex-{CODEX_VERSION}-linux-{cpu}.tgz"
    download(f"https://registry.npmjs.org/@openai/codex/-/{archive.name}", archive, CODEX_SHA512[cpu])
    triple = {"x64": "x86_64", "arm64": "aarch64"}[cpu]
    name = f"package/vendor/{triple}-unknown-linux-musl/bin/codex"
    path = stage / "codex"
    with tarfile.open(archive, "r:gz") as package:
        files = [m for m in package if m.name == name]
        if len(files) != 1 or not files[0].isfile():
            raise ValueError("Expected a single regular Codex executable in the platform package.")
        with package.extractfile(files[0]) as source, path.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    path.chmod(0o755)
    return path


def build_rtc(stage):
    source = stage / "rtc"
    build = stage / "build"
    archive = stage / "rtc.zip"
    url = f"{setup.RTC_REPO}/releases/download/{setup.RTC_TAG}/libdatachannel-{setup.RTC_TAG}.zip"
    download(url, archive, RTC_SOURCE_SHA)
    with ZipFile(archive) as z:
        z.extractall(source)
    setup.run("cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
              "-DCMAKE_SHARED_LINKER_FLAGS=-static-libstdc++ -Wl,--exclude-libs,libstdc++.a",
              "-DBUILD_SHARED_LIBS=ON", "-DNO_MEDIA=OFF", "-DNO_WEBSOCKET=ON",
              "-DNO_TESTS=ON", "-DNO_EXAMPLES=ON")
    setup.run("cmake", "--build", build, "--target", "datachannel", "-j2")
    shutil.copyfile(build / RTC, stage / RTC)


def fetch_rtc(stage):
    with ZipFile(RTC_RELEASE.fetch(stage)) as z:
        for name in (RTC, "THIRD_PARTY_NOTICES.txt", "BUILD.txt"):
            (stage / name).write_bytes(z.read(name))


def check_codex(path, python):
    version = subprocess.check_output([path, "--version"], text=True).split()
    if not version or version[-1] != CODEX_VERSION:
        raise ValueError(f"Expected Codex CLI {CODEX_VERSION}")
    setup.run(python, "-B", "-m", "unittest", "tests.integration.test_codex",
              env={**os.environ, "SKYDIVELIGHT_TEST_CODEX": str(path)})


def install(root, python, *, host_build=False, client=False):
    """Validate both staged and pre-existing files before adding missing components."""
    native = root / "native"
    native.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=native) as tmp:
        stage = Path(tmp)
        files = []
        library = native / RTC
        if not library.is_file():
            if use_source(host_build):
                build_rtc(stage)
            else:
                fetch_rtc(stage)
                for note in ("THIRD_PARTY_NOTICES.txt", "BUILD.txt"):
                    name = "libdatachannel-" + note
                    (stage / note).rename(stage / name)
                    files.append(name)
            library = stage / RTC
            files.append(RTC)
        setup.run(python, "-c", "from transport._native import check_library; import sys; check_library(sys.argv[1])",
                  library)
        if not client:
            codex = native / "codex"
            if not codex.is_file():
                codex = fetch_codex(stage)
                files.append("codex")
            check_codex(codex, python)
        for name in files:
            os.replace(stage / name, native / name)
