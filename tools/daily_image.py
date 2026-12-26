"""Manage the official daily engine image. The host retains the Harness and ASR environments."""
import argparse
import os
import re
from pathlib import Path
import shutil
import stat
import subprocess
import sys

from skydivelight.settings import DAILY_VERSION, home

ROOT = Path(__file__).resolve().parents[1]
BASE = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
IMAGE = "skydivelight-engine:daily-f247de72b"


def build(*, dry_run):
    command = ["docker", "build", "--platform", "linux/amd64", "-f", "tools/daily.Dockerfile",
               "--build-arg", "BASE=" + BASE, "--build-arg", "VERSION=" + DAILY_VERSION,
               "--tag", IMAGE, "."]
    print(" ".join(command), flush=True)
    if not dry_run:
        if shutil.which("docker") is None:
            raise ValueError("Docker is required for --daily-image. Omit it to install the portable wheel.")
        subprocess.run(command, cwd=ROOT, check=True)


def private_dir(folder, uid):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise ValueError("choose an owner-only directory (0700) for the engine socket or local lease")


def _snapshot_args(argv, snapshot):
    """Rewrite only the positional path, even for 'serve --model qwen qwen'."""
    from skydivelight.cli import engine

    class Token(str):
        pass

    offset = 2 if argv[0] == "doctor" else 1
    tokens = [Token(value) for value in argv[offset:]]
    options = argparse.ArgumentParser(allow_abbrev=False)
    engine(options)
    options.register("type", Path, lambda token: token)
    original = options.parse_args(tokens).weights
    return [*argv[:offset], *(str(snapshot) if token is original else str(token) for token in tokens)]


def command(argv, *, uid, gid, devices, directory):
    """Resolve host paths without creating a lease. Only the endpoint directory is writable."""
    from skydivelight.cli import config, parser
    from transport.endpoints import address
    args = parser().parse_args(argv)
    args.print_config = True
    cfg = config(args)
    service, model = cfg["service"], cfg["model"]
    endpoint = Path(service["socket"]) if "socket" in service else address(service["url"])
    weights = args.weights.expanduser() if args.weights else Path(model["weights"])
    if not weights.is_dir():
        raise ValueError("missing model directory")
    if devices is not None and devices.strip() in ("", "-1", "none", "void"):
        raise ValueError("no GPUs selected")
    gpu = "all" if devices in (None, "all") else '"device=' + devices + '"'
    shm = os.environ.get("SKYDIVELIGHT_SHM_SIZE", "16g")
    if not re.fullmatch(r"[1-9][0-9]*[bkmgBKMG]?", shm):
        raise ValueError("SKYDIVELIGHT_SHM_SIZE must be a positive Docker size, e.g. 32g")
    cmd = ["docker", "run", "--rm", "--pull=never", "--init", "--network", "host", "--shm-size", shm,
           "--user", f"{uid}:{gid}", "--gpus", gpu, "--workdir", str(Path.cwd()),
           "-e", "HOME=/tmp/sky", "-e", "SKYDIVELIGHT_HOME=/state"]

    def mount(src, dst, *, writable=False):
        if any(ch in str(src) + str(dst) for ch in (',', '"')) or Path(src).resolve() == Path("/"):
            raise ValueError("choose a dedicated directory without commas or quotes")
        spec = f"type=bind,src={src},dst={dst}"
        cmd.extend(["--mount", spec if writable else spec + ",readonly"])

    weights = Path(os.path.abspath(weights))
    resolved = weights.resolve()
    # A Hub snapshot may reference blobs outside its own directory.
    if resolved.parent.name == "snapshots" and (resolved.parent.parent / "blobs").is_dir():
        if resolved != weights:
            argv = _snapshot_args(argv, resolved) if args.weights else [*argv, str(resolved)]
        weights = resolved.parent.parent
    mount(weights.resolve(), weights)
    files = [args.config, args.lease_file, model.get("profile"),
             *(service.get(key) for key in ("ca", "certificate", "key"))]
    for file in dict.fromkeys(Path(os.path.abspath(p)) for p in files if p):
        if not file.is_file():
            raise ValueError(f"missing deployment file: {file.name}")
        if not file.is_relative_to(weights):
            mount(file.resolve(), file)

    if isinstance(endpoint, Path):
        folder = endpoint.parent
        protected = {Path.home().resolve(), directory.resolve(), Path.cwd().resolve(), weights.resolve()}
        if args.config:
            protected.add(args.config.resolve().parent)
        if not endpoint.is_absolute() or folder.resolve() in protected:
            raise ValueError("choose a dedicated private subdirectory for the engine socket")
        private_dir(folder, uid)
        mount(folder, folder, writable=True)
    elif not args.lease_file and service.get("lease") == "<local>":
        folder = directory / "run"
        private_dir(folder, uid)
        mount(folder.resolve(), "/state/run", writable=True)
    return [*cmd, IMAGE, *argv]


def launch(argv):
    from skydivelight.cli import main
    if any(x in argv for x in ("--print-config", "--help", "-h")):
        return main(argv)
    if sys.platform != "linux":
        raise ValueError("launch the daily engine on Linux x86-64")
    cmd = command(argv, uid=os.getuid(), gid=os.getgid(), directory=home(),
                  devices=os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("NVIDIA_VISIBLE_DEVICES")))
    os.execvp(cmd[0], cmd)
