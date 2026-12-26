"""Source checkout helpers for starting a Linux engine or local vLLM speech service."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import stat
import sys


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skydivelight.cuda import memory_fraction, runtime_env


def _clear_stale_socket(path):
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(entry.st_mode) or entry.st_uid != os.getuid():
        raise ValueError(f"Refusing to replace a non-socket or foreign endpoint: {path}")
    # A process that has bound but not yet listened also returns ECONNREFUSED.
    # Check kernel registrations as well, and fail closed when the table is unavailable.
    with open("/proc/net/unix", encoding="utf-8", errors="surrogateescape") as table:
        for row in table:
            fields = row.rstrip("\n").split(maxsplit=7)
            if len(fields) < 8:
                continue
            bound = Path(fields[-1])
            if bound.name == path.name and (not bound.is_absolute() or bound.resolve() == path.resolve()):
                raise ValueError(f"ASR endpoint is already bound: {path}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            pass
        else:
            raise ValueError(f"ASR endpoint is active: {path}")
    if not os.path.samestat(entry, path.lstat()):
        raise ValueError("ASR endpoint changed during startup")
    path.unlink()
    print("Removed a stale local ASR socket.", file=sys.stderr, flush=True)


@contextmanager
def speech_socket(path):
    """Serialize our launchers across exec, without truncating or unlinking a lock file."""
    import fcntl

    parent = path.parent.lstat()
    if (not path.is_absolute() or not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.getuid() or parent.st_mode & 0o077):
        raise ValueError("Use a private ASR socket directory owned by this user (mode 700)")
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError("Invalid ASR startup lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Local ASR is already starting or running") from exc
        if path.name != "asr-http.sock" and os.path.lexists(path):
            raise ValueError("Refusing to replace a custom ASR endpoint")
        _clear_stale_socket(path)
        os.set_inheritable(fd, True)
        yield
    finally:
        os.close(fd)


def start_asr(executable, model, path, env, *, tp=1, utilization=None):
    command = [str(executable), "serve", str(model), "--served-model-name", "speech",
               "--tensor-parallel-size", str(tp), "--uds", str(path)]
    if utilization is not None:
        command.extend(["--gpu-memory-utilization", str(memory_fraction(utilization))])
    if not os.access(executable, os.X_OK):
        raise ValueError("Install the ASR environment with vLLM first")
    env = runtime_env(executable, env)
    with speech_socket(path):
        print("Starting speech model. Wait until /v1/models lists speech.", file=sys.stderr, flush=True)
        os.execve(executable, command, env)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    roles = cli.add_subparsers(dest="role", required=True)
    engine = roles.add_parser("engine", help="Run in the activated engine environment")
    engine.add_argument("config", type=Path)
    speech = roles.add_parser("asr", help="Run in the activated ASR environment")
    speech.add_argument("weights", type=Path)
    speech.add_argument("--uds", type=Path, required=True)
    speech.add_argument("--gpu-memory-utilization", type=memory_fraction)
    args = cli.parse_args()
    folder = Path(sys.executable).parent
    if args.role == "asr":
        return start_asr(folder / "vllm", args.weights, args.uds, os.environ,
                         utilization=args.gpu_memory_utilization)
    exe = folder / "skydivelight-inference"
    os.execve(exe, [str(exe), str(args.config)], runtime_env(exe, os.environ))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
