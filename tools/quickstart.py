"""Install from source or explicitly start one role in a dedicated environment."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from tools.launch_runtime import memory_fraction, runtime_env, start_asr


HOME = Path.home() / ".skydivelight" / "quickstart"
RTC_REPO = "https://github.com/paullouisageneau/libdatachannel"
RTC_TAG = "v0.25.0"
RTC_SHA256 = "9b7b0bc1446af329290adccde2bc17034991b09ec23321e64115ac8fd9330e52"
VLLM = ("https://wheels.vllm.ai/63e71198aabc0bede331cbc32fc7bbba9283d881/"
        "vllm-0.36.0rc1.dev694%2Bg63e71198a-cp311-abi3-manylinux_2_28_x86_64.whl"
        "#sha256=4f76ae101a74f377e025162b72b8751f58566d8bca035972ae596a75ee553a3a")


def run(*args, **kwargs):
    subprocess.run(args, cwd=kwargs.pop("cwd", ROOT), check=True, **kwargs)


@contextmanager
def package_source(root):
    """A previous setuptools build can contain removed or renamed modules."""
    if not any((folder / "build/lib").is_dir() for folder in (root, root / "inference")):
        yield root
        return
    with tempfile.TemporaryDirectory(prefix="sky-build-") as temp:
        dest = Path(temp)
        spec = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        build = spec["tool"]["setuptools"]
        files = [root / name for name in ("LICENSE", "README.md", "pyproject.toml",
                                          "inference/pyproject.toml", "inference/LICENSE")]
        for package in ["inference", *build["packages"]["find"]["include"]]:
            if "." not in package:
                files.extend(path for path in (root / package).rglob("*.py")
                             if "build" not in path.relative_to(root).parts)
        for package, patterns in build.get("package-data", {}).items():
            folder = root.joinpath(*package.split("."))
            for pattern in patterns:
                files.extend(folder.glob(pattern))
        for path in files:
            target = dest / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        yield dest


def install_packages(python, packages):
    if "-e" in packages:  # Editable macOS builds need the persistent checkout.
        run(python, "-m", "pip", "install", *packages)
        return
    with package_source(ROOT) as source:
        run(python, "-m", "pip", "install", *packages, cwd=source)


def environment(home, role, *packages):
    dest = home / ("venv-" + role)
    run(sys.executable, "-m", "venv", dest)
    python = dest / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    run(python, "-m", "pip", "install", "--upgrade", "pip")
    install_packages(python, packages)
    run(python, "-m", "pip", "check")
    return python


def rtc_source(home):
    src = home / "libdatachannel"
    if not src.exists():
        run("git", "clone", "--branch", RTC_TAG, "--depth", "1", RTC_REPO + ".git", src)
    tag = subprocess.check_output(["git", "describe", "--tags", "--exact-match"], cwd=src, text=True)
    if tag.strip() != RTC_TAG:
        raise ValueError(f"Expected libdatachannel {RTC_TAG} at {src}")
    run("git", "-C", src, "submodule", "update", "--init", "--recursive", "--depth", "1")
    return src


def install_server(home, with_asr=False, *, tls=False):
    from tools import runtime_native
    runtime_native.requirements(home)
    verify_engine(environment(home, "engine", VLLM, "./inference", ".[engine]"))
    server = environment(home, "server", "./inference", ".[server,tls]" if tls else ".[server]")
    runtime_native.install(home, server)
    if with_asr:
        environment(home, "asr", "vllm[audio]==0.35.0")
        environment(home, "speech", ".[speech]")

def verify_engine(engine):
    env = runtime_env(engine, os.environ)
    run(engine, "-c", "import vllm; from inference.vllm_backend.compatibility import check_runtime; "
        "check_runtime(vllm.__version__)", env=env)
    run(engine, "-m", "tests.engine.vllm_contract", "-v", env=env)
    run(engine, "-c", "import torch; print('Visible CUDA devices:', torch.cuda.device_count())", env=env)


def runtime(python, env):
    return subprocess.check_output([python, "-c", "import vllm; print(vllm.__version__)"],
                                   text=True, env=env).strip().splitlines()[-1]


def client_address(value):
    from transport.endpoints import DesktopAddress
    return DesktopAddress.parse(DesktopAddress(value, 7443).url)


def listener_address(value):
    from transport.trusted import bind_address
    try:
        return client_address(bind_address(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a listening IP without a port") from exc


def gpu_ids(value):
    parts = [part.strip() for part in value.split(",")]
    if not all(i.isascii() and i.isdecimal() for i in parts):
        raise ValueError("Expected comma-separated GPU indices, e.g. 0,1")
    return checked_ids([int(i) for i in parts])


def checked_ids(ids):
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected a list of non-negative GPU indices in launch.toml")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate GPU index")
    return ids


def device_env(ids):
    env = os.environ.copy()
    if ids:
        visible = env.get("CUDA_VISIBLE_DEVICES")
        devices = [str(i) for i in ids]
        if visible is not None:
            pool = [item.strip() for item in visible.split(",")]
            if max(ids) >= len(pool) or any(not item or item == "-1" for item in pool):
                raise ValueError("GPU indices must be within CUDA_VISIBLE_DEVICES")
            devices = [pool[i] for i in ids]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    return env


def profiles(model, weights, address, version, asr_socket=None, tp=None, *, server_name=None, tls=False):
    """Same-host example. Both processes use the private Unix socket directory for their lease."""
    qwen = model == "qwen"
    tuning = "" if qwen else "engram_config = { cpu_offload = true }\n"
    speech = ""
    if asr_socket is not None:
        url = "unix:" + Path(asr_socket).absolute().as_uri().removeprefix("file:")
        speech = f"\n[asr]\nurl = {json.dumps(url)}\n"
    engine = f"""[service]
socket = "run/inference.sock"

[model]
adapter = "{model}"
weights = {json.dumps(str(weights), ensure_ascii=False)}
version = {json.dumps(version)}

[engine]
tp = {tp or (1 if qwen else 4)}
ranks = 1
max_model_len = 131072
trust_local_tokenizer = {str(qwen).lower()}

[engine.tuning]
gpu_memory_utilization = 0.90
{tuning}
[sampling]
thinking = 512
"""
    identity = f'server_name = {json.dumps(server_name or address.host)}\n' if tls else ""
    server = f"""[access]
mode = "{'trusted' if tls else 'external'}"

[network]
url = "{address.url}"
{identity}

[rtc]
library = "native/libdatachannel.so"
port_range = [50000, 50100]
reorder_video = true

[server]
model = "{model.upper()}"
language = "en"
scale = "auto"
editable = ["language", "scale", "thinking"]
max_thinking = 512
allow_overlay = true
allow_input = false
{speech}
[foreground]
socket = "run/inference.sock"
version = {json.dumps(version)}
rank = 0
transfer = "auto"

[cli]
executable = "native/codex"
context_window = 131072
auto_compact_token_limit = 106496

[observation]
early = true
force = true
"""
    return {"engine.toml": engine, "server.toml": server}


def configure(home, args):
    if any((home / name).exists() for name in ("engine.toml", "server.toml", "launch.toml")):
        raise ValueError(f"Existing profiles in {home}. Edit them directly or use a new --home.")
    weights = args.weights.resolve()
    if not (weights / "config.json").is_file():
        raise ValueError("Expected a local model snapshot containing config.json")
    if args.model == "qwen" and not args.trust_local_tokenizer:
        raise ValueError("Qwen4 requires --trust-local-tokenizer")
    if args.model != "qwen" and args.trust_local_tokenizer:
        raise ValueError("Remove --trust-local-tokenizer for DeepSeek")
    if bool(args.asr_model) != bool(args.asr_gpus) or (args.asr_model and args.asr_socket):
        raise ValueError("Use --asr-model and --asr-gpus together, or supply --asr-socket")
    budget = args.asr_gpu_memory_utilization
    if budget is not None and not args.asr_model:
        raise ValueError("--asr-gpu-memory-utilization requires a local --asr-model")
    speech = args.asr_socket.resolve() if args.asr_socket else None
    launch = []
    if args.gpus:
        launch.extend(["[engine]", f"gpus = {json.dumps(args.gpus)}"])
    if args.asr_model:
        model = args.asr_model.resolve()
        if not (model / "config.json").is_file():
            raise ValueError("Expected --asr-model to point to a snapshot containing config.json")
        device_env(args.asr_gpus)
        speech = home / "run/speech.sock"
        launch.extend(["[asr]", f"model = {json.dumps(str(model), ensure_ascii=False)}",
                       f"gpus = {json.dumps(args.asr_gpus)}"])
        if budget is not None:
            launch.append(f"gpu_memory_utilization = {memory_fraction(budget)}")
    engine = home / "venv-engine/bin/python"
    env = runtime_env(engine, device_env(args.gpus))
    version = runtime(engine, env)
    flags = ["--trust-local-tokenizer"] if args.trust_local_tokenizer else []
    run(engine, "-m", "tests.engine.native_tools", "--model", args.model, "--tokenizer",
        weights, "--version", version, *flags, env=env)
    (home / "run").mkdir(mode=0o700, exist_ok=True)
    client = args.server_name or args.address
    files = profiles(args.model, weights, args.address, version, speech, len(args.gpus),
                     server_name=client.host, tls=args.tls)
    if launch:
        files["launch.toml"] = "\n".join(launch) + "\n"
    for name, data in files.items():
        with (home / name).open("x", encoding="utf-8") as f:
            f.write(data)
    for role in ("engine", "server"):
        run(home / f"venv-{role}/bin/skydivelight-doctor", role, home / f"{role}.toml",
            env=env if role == "engine" else None)
    print(f"Client address: {client.authority}")


def install_windows(home, native_dir, *, tls=False):
    tools = [] if native_dir else ["cmake>=4.2"]
    python = environment(home, "client", ".[client,tls]" if tls else ".[client]", *tools)
    windows_native(home, python, native_dir, build=not native_dir)


def windows_native(home, python, native_dir, *, build=False):
    from tools.windows_native import provision
    run(python, "-c", "import tkinter, av")
    provision(home, python, native_dir, build=build, rtc_repo=RTC_REPO, rtc_tag=RTC_TAG,
              rtc_sha=RTC_SHA256, run=run)
    dest = home / "native"
    config = home / "client.toml"
    if not config.exists():
        with config.open("xb") as f:
            f.write((ROOT / "deployment/examples/url-client.toml").read_bytes())
    else:
        client = tomllib.loads(config.read_text(encoding="utf-8")).get("client", {})
        installed = dest / "skydivelight_capture.dll"
        if (home / client.get("capture_library", "")).resolve() != installed.resolve():
            print(f"Kept {config}. To use the installed capture library, set "
                  '[client] capture_library = "native/skydivelight_capture.dll".')
    run(python, "-m", "deployment.doctor", "client", config, "--local-media")


def install_macos(home, openssl):
    python = environment(home, "macos", "-e", ".[macos,tls]", "pyinstaller", "cmake")
    macos_native(home, python, openssl)


def macos_native(home, python, openssl):
    env = {**os.environ, "PATH": str(python.parent) + os.pathsep + os.environ["PATH"]}
    run("bash", "deployment/macos/rtc.sh", rtc_source(home), openssl.resolve(), env=env)
    run("bash", "deployment/macos/build.sh", env=env)


def start(home, role):
    windows = role == "windows"
    settings = home / "launch.toml"
    launch = tomllib.loads(settings.read_text("utf-8")) if not windows and settings.exists() else {}
    if role in ("asr", "gateway"):
        if "asr" not in launch:
            raise ValueError("Configure --asr-model and --asr-gpus first")
        upstream = str(home / "run/asr-http.sock")
        if role == "gateway":
            gateway = home / "venv-speech/bin/skydivelight-speech"
            return os.execv(gateway, [str(gateway), "--upstream", upstream, "--model", "speech",
                                      "--listen", str(home / "run/speech.sock")])
        asr = launch["asr"]
        ids = checked_ids(asr["gpus"])
        vllm = home / "venv-asr/bin/vllm"
        return start_asr(vllm, asr["model"], Path(upstream), device_env(ids), tp=len(ids),
                         utilization=asr.get("gpu_memory_utilization"))
    name = "client" if windows else role
    config = home / f"{name}.toml"
    folder = home / f"venv-{name}" / ("Scripts" if windows else "bin")
    program = {"engine": "inference", "server": "server", "client": "client"}[name]
    launcher = folder / ("skydivelight-" + program + (".exe" if windows else ""))
    if not config.is_file() or not launcher.is_file():
        raise ValueError(f"Missing {name} installation or profile in {home}. See README.md#quick-start")
    if role == "server":
        run(folder / "skydivelight-doctor", "server", config, "--online")
    if role == "engine":
        env = os.environ
        if "engine" in launch:
            ids = checked_ids(launch["engine"]["gpus"])
            if tomllib.loads(config.read_text("utf-8"))["engine"]["tp"] != len(ids):
                raise ValueError("engine.toml tp must match the GPU count in launch.toml")
            env = device_env(ids)
        return os.execve(launcher, [str(launcher), str(config)], runtime_env(launcher, env))
    if windows:
        run(launcher, config)
    else:
        os.execv(launcher, [str(launcher), str(config)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=HOME, help="Dedicated install directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start", help="Launch an installed role").add_argument(
        "role", choices=["engine", "asr", "gateway", "server", "windows"])
    server = commands.add_parser("server", help="Install the engine and Harness")
    server.add_argument(
        "--with-asr", action="store_true", help="Also install the speech model runtime and gateway")
    config = commands.add_parser("configure", help="Check weights and create single-host profiles")
    config.add_argument("--model", choices=["qwen", "deepseek"], required=True)
    config.add_argument("--weights", type=Path, required=True)
    config.add_argument("--host", dest="address", type=listener_address, required=True,
                        help="Listening IP without port")
    config.add_argument("--tls", action="store_true", help="Use built-in TLS with a pinned server certificate")
    config.add_argument("--server-name", type=client_address,
                        help="IP or DNS name clients use (default: --host)")
    config.add_argument("--trust-local-tokenizer", action="store_true", help="Use Qwen4's local tokenizer")
    config.add_argument("--gpus", type=gpu_ids, default=[], help="Model GPU indices in visible device order")
    config.add_argument("--asr-model", type=Path, help="Local ASR model directory")
    config.add_argument("--asr-gpus", type=gpu_ids, help="ASR GPU indices in visible device order")
    config.add_argument("--asr-gpu-memory-utilization", type=memory_fraction,
                        help="Optional vLLM memory fraction per ASR GPU (default: use vLLM policy)")
    config.add_argument("--asr-socket", type=Path, help="Existing skydivelight speech gateway socket")
    windows = commands.add_parser("windows", help="Install the Windows client and check media offline")
    for installer in (server, windows):
        installer.add_argument("--tls", action="store_true", help="Install optional built-in TLS support")
    windows.add_argument("--native-dir", type=Path, help="Use both trusted DLLs instead of building/downloading")
    commands.add_parser("macos", help="Build the Apple Silicon app").add_argument(
        "--openssl", type=Path, required=True, help="Prefix containing static arm64 OpenSSL libraries")
    args = parser.parse_args()
    role = args.role if args.command == "start" else args.command
    expected = {"windows": "win32", "macos": "darwin"}.get(role, "linux")
    if sys.platform != expected:
        parser.error(f"Run {role} on {expected}")
    home = args.home.expanduser().resolve()
    if args.command == "start":
        return start(home, role)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.command == "server":
        install_server(home, args.with_asr, tls=args.tls)
    elif args.command == "configure":
        configure(home, args)
    elif args.command == "windows":
        install_windows(home, args.native_dir, tls=args.tls)
    else:
        install_macos(home, args.openssl)
    print(f"Ready: {home}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
