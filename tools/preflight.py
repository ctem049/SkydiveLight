"""Source checkout preflight. Uses only the standard library, never installs or opens devices."""
import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from skydivelight.settings import home
from tools import daily_image, runtime_native, windows_native as win
from tools.artifacts import verify


@dataclass(frozen=True)
class Check:
    status: str
    message: str


def require(condition, success, remedy):
    return Check("OK", success) if condition else Check("FAIL", remedy)


def command(*args, timeout=12):
    try:
        result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return False, ""
    return result.returncode == 0, result.stdout.strip()


def storage(folder, name, suggested):
    path = Path(folder).resolve()
    while not path.exists() and path.parent != path:
        path = path.parent
    try:
        free = shutil.disk_usage(path).free / 2**30
    except OSError:
        return Check("FAIL", f"{name}: cannot check disk space. Check path and permissions.")
    if not path.is_dir() or not os.access(path, os.W_OK):
        return Check("FAIL", f"{name}: choose a writable directory.")
    label = f"{name}: {free:.1f} GiB free"
    if free < suggested:
        return Check("WARN", f"{label}. Allow about {suggested} GiB for a fresh install or choose another disk.")
    return Check("OK", label)


def windows_requirements(build, native_dir):
    yield require(sys.maxsize > 2**32 and platform.machine().lower() in ("amd64", "x86_64"),
                  "Windows x64", "Use 64-bit x86 Python on Windows x64.")
    # Import only. Do not create a Tk window or request access to a microphone.
    ok, _ = command(sys.executable, "-I", "-B", "-c", "import tkinter")
    yield require(ok, "Tk import", "Install the Tcl/Tk option in Python for Windows.")
    import ctypes
    try:
        for lib in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            ctypes.WinDLL(lib, winmode=0x800)  # system32 only
    except OSError:
        yield Check("WARN", "Check the Microsoft Visual C++ x64 runtime: https://aka.ms/vs/17/release/vc_redist.x64.exe")
    if native_dir:
        for name in (win.CAPTURE, win.RTC):
            yield require((native_dir / name).is_file(), name, f"Missing {name} in --native-dir.")
    elif build:
        finder = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
        ok, location = command(str(finder), "-latest", "-products", "*", "-requires",
                               "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath")
        sdk = Path(os.environ.get("ProgramFiles(x86)", "")) / "Windows Kits/10/Include"
        if not (ok and location and any(sdk.glob("*/cppwinrt/winrt/base.h"))):
            yield Check("WARN", "Check Visual Studio Desktop development with C++ and Windows SDK with C++/WinRT.")
        else:
            yield Check("OK", "MSVC and C++/WinRT headers")
    else:
        yield require(win.fingerprint() == win.SOURCE_SHA, f"Windows capture {win.TAG}",
                      "Native sources differ from the release. Use --build-native.")
        local = win.RELEASE.local
        if local.is_file():
            try:
                verify(local, win.BINARY_SHA)
            except ValueError as exc:
                yield Check("FAIL", str(exc))
            else:
                yield Check("OK", "Local release SHA256")
        elif not shutil.which("gh"):
            yield Check("WARN", f"Private release? Sign in with GitHub CLI or place {win.CAPTURE} in dist/{win.TAG}/.")


def gpu_report(text, selected, required):
    entries = {}
    for row in text.splitlines():
        fields = [f.strip() for f in row.split(",")]
        if len(fields) == 4 and fields[0].isdigit():
            index, uuid, total, free = fields
            entries[index] = (uuid, total, free)
    visible = list(entries)
    if selected is not None and selected != "all":
        visible = []
        for value in selected.split(","):
            index = next((k for k, (uuid, _, _) in entries.items() if value.strip() in (k, uuid)), None)
            if index is None or index in visible:
                yield Check("FAIL", "Unknown or duplicate GPU selection. Check CUDA_VISIBLE_DEVICES.")
                return
            visible.append(index)
    yield require(len(visible) >= required, f"{len(visible)} GPUs visible",
                  f"Found {len(visible)} GPUs, need {required} for the selected plan. Check GPU allocation.")
    for key in visible:
        _, total, free = entries[key]
        msg = f"GPU {key}: {free}/{total} MiB free"
        if not free.isdigit() or not total.isdigit() or int(free) < int(total) * .8:
            yield Check("WARN", msg + ". Check the VRAM budget and competing workloads before launch.")
        else:
            yield Check("OK", msg)


def gpu_checks(required, docker):
    query = ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"]
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("NVIDIA_VISIBLE_DEVICES"))
    ok, result = command(*query)
    if not ok:
        reason = "NVML driver/library mismatch" if "mismatch" in result.lower() else "nvidia-smi failed"
        yield Check("FAIL", f"{reason}. Check host NVIDIA drivers and libraries.")
    else:
        yield from gpu_report(result, selected, required)
    if not docker:
        return
    ok, _ = command("docker", "info", "--format", "{{.ServerVersion}}")
    if not ok:
        yield Check("FAIL", "Cannot reach Docker. Install Docker and check daemon access.")
        return
    ok, _ = command("docker", "buildx", "version")
    yield require(ok, "Docker Buildx", "Install docker-buildx-plugin for BuildKit.")
    for image in (daily_image.BASE, daily_image.IMAGE):
        if command("docker", "image", "inspect", "--format", "{{.Id}}", image)[0]:
            break
    else:
        yield Check("WARN", "No local engine image. Repeat the GPU container check after installing the engine.")
        return
    if selected in ("", "-1", "none", "void"):
        return
    gpus = "all" if selected in (None, "all") else '"device=' + selected + '"'
    ok, result = command("docker", "run", "--rm", "--pull=never", "--network=none", "--gpus", gpus,
                         "--entrypoint", "nvidia-smi", image, *query[1:], timeout=30)
    if not ok:
        yield Check("FAIL", "GPU container failed. Check NVIDIA Container Toolkit, driver and Docker GPU access.")
    else:
        yield Check("OK", "GPU container probe")
        yield from gpu_report(result, None, required)


def linux_requirements(args):
    client = args.role == "client"
    root = home()
    try:
        runtime_native.requirements(root, host_build=args.host_build, client=client)
    except ValueError as exc:
        yield Check("FAIL", str(exc))
        return
    yield Check("OK", runtime_native.plan(root, host_build=args.host_build, client=client))
    if (root / "native" / runtime_native.RTC).is_file() or runtime_native.use_source(args.host_build):
        return
    libc, version = platform.libc_ver()
    parts = version.split(".")[:2]
    if libc != "glibc" or not all(i.isdigit() for i in parts) or tuple(map(int, parts)) < (2, 34):
        yield Check("FAIL", "Linux x64 RTC requires glibc 2.34+. Try --host-build on this system.")
    ok, _ = command(sys.executable, "-I", "-B", "-c", "import ctypes; ctypes.CDLL('libssl.so.3')")
    yield require(ok, "OpenSSL 3", "Install the OpenSSL 3 runtime or use --host-build with local headers.")
    release = runtime_native.RTC_RELEASE
    if not release.local.is_file() and not shutil.which("gh"):
        yield Check("WARN", f"Private release? Sign in with GitHub CLI or place {release.name} in dist/{release.tag}/.")


def checks(args):
    yield Check("OK", "Python " + platform.python_version())
    yield require(all(importlib.util.find_spec(p) is not None for p in ("venv", "ensurepip")),
                  "venv and ensurepip", "Install python3-venv for this Python version or choose a full Python.")
    yield storage(home(), "SKYDIVELIGHT_HOME", 3 if args.role == "client" else 10)
    yield storage(os.getenv("TMPDIR") or os.getenv("TEMP") or os.getenv("TMP") or
                  ("/tmp" if os.name != "nt" else Path.home()), "Temporary storage", 2)
    if args.role == "client":
        if sys.platform == "win32":
            yield from windows_requirements(args.build_native, args.native_dir)
        elif sys.platform == "darwin":
            yield require(platform.machine() == "arm64" and bool(shutil.which("xcrun")),
                          "Apple Silicon and xcrun", "Use Apple Silicon and install Xcode command line tools.")
            yield Check("WARN", "Supply the arm64 OpenSSL prefix to install client --openssl.")
        else:
            yield from linux_requirements(args)
            yield Check("WARN", "X11 display, media and device access require separate client checks.")
        return
    if args.role == "harness" and sys.platform == "linux":
        yield from linux_requirements(args)
        return
    if sys.platform != "linux" or platform.machine() != "x86_64":
        yield Check("FAIL", "Run the standard server and ASR install on Linux x86-64.")
        return
    if args.role == "asr":
        yield from gpu_checks(1, False)
        return
    yield from linux_requirements(args)
    if args.model:
        # Follow the documented example only. The probe never adjusts inference settings.
        count = (4 if args.model == "deepseek" else 1) * (1 if args.shared else 2)
        if args.model == "qwen":
            count += 1  # ASR runs on this host in the Qwen example.
        if not args.weights:
            yield storage(Path("models"), "Model download", 500 if args.model == "deepseek" else 80)
        else:
            yield Check("OK", "Skipping download budget for local weights")
    else:
        count = 1
    if args.weights:
        yield require((args.weights / "config.json").is_file(), "Model config present",
                      "Check --weights. Expected a local directory with config.json.")
    yield from gpu_checks(count, not args.native_engine)


def parse(argv):
    parser = argparse.ArgumentParser(prog="python sky.py doctor", description=__doc__, allow_abbrev=False)
    parser.add_argument("role", choices=("server", "harness", "client", "asr"))
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.add_argument("--model", choices=("deepseek", "qwen"), help="check the documented GPU layout")
    parser.add_argument("--shared", action="store_true", help="single inference instance")
    parser.add_argument("--host-build", action="store_true", help="build the Linux RTC library from source")
    parser.add_argument("--native-engine", action="store_true", help="check a non-container vLLM deployment")
    parser.add_argument("--weights", type=Path)
    native = parser.add_mutually_exclusive_group()
    native.add_argument("--build-native", action="store_true")
    native.add_argument("--native-dir", type=Path)
    args = parser.parse_args(argv)
    if args.role != "server" and (args.model or args.shared or args.weights or args.native_engine):
        parser.error("server options require doctor server")
    if args.host_build and (args.role == "asr" or sys.platform != "linux"):
        parser.error("--host-build applies to Linux Harness or X11 client installation")
    if args.shared and not args.model:
        parser.error("--shared requires --model")
    if (args.build_native or args.native_dir) and (args.role != "client" or sys.platform != "win32"):
        parser.error("native options require the Windows client")
    return args


def main(argv):
    results = list(checks(parse(argv)))
    for item in results:
        print(f"[{item.status}] {item.message}")
    print("Preflight only. Downloads, model loading and live sessions require separate checks.")
    return int(any(item.status == "FAIL" for item in results))
