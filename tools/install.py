"""Bootstrap a role using the invoking Python. No shell activation or global PATH edits."""
import argparse
from importlib import metadata
from pathlib import Path
import platform
import sys

from skydivelight.settings import ENGINE_VERSION, home
from tools import quickstart as setup, runtime_native

ASR_VERSION = "0.35.0"


def packages(role, args):
    if role == "engine":
        return [*([] if args.use_installed_vllm else [setup.VLLM]), "./inference", ".[engine,download,tls]"]
    if role == "runtime":
        return ["./inference", ".[server,tls]"]
    if role == "asr":
        if args.backend == "nemotron":
            return [".[speech,download]", "torch", "transformers", "numpy", "librosa", "soundfile"]
        if args.backend == "gateway":
            return [".[speech]"]
        return [".[speech,download]", *([] if args.use_installed_vllm else [f"vllm[audio]=={ASR_VERSION}"])]
    if role == "download":
        return [".[download]"]
    if sys.platform == "darwin":
        return ["-e", ".[macos,tls]", "pyinstaller", "cmake"]
    if sys.platform == "win32":
        return [".[client,tls]", *(["cmake>=4.2"] if args.build_native else [])]
    return [".[client,x11,tls]"]


def current(role, args, requirements):
    if role == "engine" or (role == "asr" and args.backend == "vllm"):
        try:
            version = metadata.version("vllm")
        except metadata.PackageNotFoundError:
            version = None
        if args.use_installed_vllm and not version:
            raise ValueError("--use-installed-vllm requires vLLM in the current interpreter")
        pin = ENGINE_VERSION if role == "engine" else ASR_VERSION
        if version and not args.use_installed_vllm:
            if version != pin:
                raise ValueError(f"vLLM {version} is already installed. Use a separate environment or "
                                 "--use-installed-vllm with a compatible build.")
            if role == "engine":
                requirements = [r for r in requirements if r != setup.VLLM]
    python = Path(sys.executable)
    setup.install_packages(python, requirements)
    setup.run(python, "-m", "pip", "check")
    return python


def install(argv):
    parser = argparse.ArgumentParser(prog="python sky.py install", description=__doc__)
    parser.add_argument("role", choices=("server", "harness", "runtime", "engine", "asr", "client", "download"))
    parser.add_argument("--with-asr", action="store_true", help="include speech in a managed server install")
    parser.add_argument("--daily-image", action="store_true",
                        help="build the pinned daily Docker engine instead of installing the portable wheel")
    parser.add_argument("--current", action="store_true", help="install into this active interpreter")
    parser.add_argument("--use-installed-vllm", action="store_true", help="use a compatible existing build")
    parser.add_argument("--backend", choices=("vllm", "nemotron", "gateway"), default="vllm")
    native = parser.add_mutually_exclusive_group()
    native.add_argument("--native-dir", type=Path, help="Windows folder containing two trusted native DLLs")
    native.add_argument("--build-native", action="store_true", help="build Windows capture locally with MSVC")
    parser.add_argument("--host-build", action="store_true",
                        help="compile missing Linux RTC library locally instead of using the verified release")
    parser.add_argument("--openssl", type=Path, help="macOS arm64 OpenSSL prefix")
    parser.add_argument("--dry-run", action="store_true", help="print installation plan without changing files")
    args = parser.parse_args(argv)
    if args.role == "harness":
        args.role = "runtime"
    roles = [args.role]
    if args.role == "server":
        if args.current:
            parser.error("install runtime, engine and optional asr individually with --current")
        roles = ["runtime", "engine"] + (["asr"] if args.with_asr else [])
    elif args.with_asr:
        parser.error("--with-asr requires server")
    if args.daily_image:
        if "engine" not in roles or args.current or args.use_installed_vllm:
            parser.error("--daily-image requires a managed server or engine install")
        roles[roles.index("engine")] = "download"
    if args.backend != "vllm" and "asr" not in roles:
        parser.error("--backend applies to ASR")
    if args.use_installed_vllm and (not args.current or args.role not in ("engine", "asr")
                                    or args.backend != "vllm"):
        parser.error("--use-installed-vllm needs --current and an engine or vLLM ASR role")
    if "client" in roles and sys.platform == "darwin" and not args.openssl:
        parser.error("specify --openssl /path/to/arm64/openssl")
    linux_client = sys.platform == "linux" and "client" in roles
    if args.host_build and not ("runtime" in roles or linux_client):
        parser.error("--host-build applies to Linux Harness or X11 client installation")
    if (args.build_native or args.native_dir) and (args.role != "client" or sys.platform != "win32"):
        parser.error("--native-dir and --build-native only apply to the Windows client")
    root = home()
    if not args.dry_run:
        if {"runtime", "engine", "asr"} & set(roles) and sys.platform != "linux":
            parser.error("install server roles on Linux")
        if "engine" in roles and not args.use_installed_vllm and platform.machine() != "x86_64":
            parser.error("the pinned engine wheel requires Linux x86-64")
        if "runtime" in roles or linux_client:
            runtime_native.requirements(root, host_build=args.host_build, client=linux_client)
        if sys.platform == "win32" and "client" in roles:
            from tools.preflight import windows_requirements
            for check in windows_requirements(args.build_native, args.native_dir):
                if check.status == "FAIL":
                    raise ValueError(check.message)
    if args.daily_image:
        if not args.dry_run and (sys.platform != "linux" or platform.machine() != "x86_64"):
            parser.error("the daily image requires Linux x86-64")
        from tools.daily_image import build
        build(dry_run=args.dry_run)
    for role in roles:
        requirements = packages(role, args)
        target = sys.executable if args.current else root / ("venv-" + role)
        print(f"{role} -> {target}\n  {' '.join(requirements)}", flush=True)
        if role == "runtime" or (role == "client" and linux_client):
            print(runtime_native.plan(root, host_build=args.host_build, client=linux_client))
        if role == "client" and sys.platform == "win32":
            from tools.windows_native import TAG
            print("Native Windows x64:", args.native_dir or ("MSVC" if args.build_native else TAG))
        if args.dry_run:
            continue
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        python = current(role, args, requirements) if args.current else setup.environment(root, role, *requirements)
        if role == "engine":
            setup.verify_engine(python)
        elif role == "runtime":
            runtime_native.install(root, python, host_build=args.host_build)
        elif role == "client":
            if sys.platform == "win32":
                setup.windows_native(root, python, args.native_dir, build=args.build_native)
            elif sys.platform == "darwin":
                setup.macos_native(root, python, args.openssl)
            else:
                runtime_native.install(root, python, host_build=args.host_build, client=True)
        elif role == "asr" and args.backend == "vllm":
            setup.run(python, "-c", "import vllm; print(vllm.__version__)")
        elif role == "asr" and args.backend == "nemotron":
            setup.run(python, "-c", "from transformers import Nemotron3_5AsrForRNNT")
        print(f"Installed {role}. Run " + ("skydivelight" if args.current else "python sky.py") + " --help")
