"""Environment for a single engine or speech worker process."""
import os
from pathlib import Path
import re
import shutil
import sys


def memory_fraction(value):
    """Leave the upstream policy untouched unless a deployment chooses a limit."""
    if not isinstance(value, (int, float, str)) or isinstance(value, bool) or not 0 < float(value) <= 1:
        raise ValueError("ASR GPU memory utilization must be in (0, 1]")
    return float(value)


def _search_path(env, key, *paths, first=False):
    old = env.get(key, "").split(os.pathsep)
    new = list(map(str, paths))
    entries = dict.fromkeys(new + old if first else old + new)
    env[key] = os.pathsep.join(p for p in entries if p)


def _runtime(toolkit):
    """Resolve a single toolkit without mixing runtime majors from different wheels."""
    libs = (toolkit / "lib64", toolkit / "lib")
    for lib in libs:
        if (lib / "libcudart.so").is_file():
            return lib / "libcudart.so"
    wheel = re.fullmatch(r"cu(\d+)", toolkit.name)
    versions = {}
    for lib in libs:
        for path in lib.glob("libcudart.so.*"):
            suffix = path.name.split(".")[2:]
            if not all(v.isdigit() for v in suffix) or not path.is_file():
                continue
            if wheel and suffix[0] != wheel[1]:
                continue
            versions.setdefault(suffix[0], set()).add(path.resolve())
    if len(versions) == 1:
        paths = next(iter(versions.values()))
        if len(paths) == 1:
            return paths.pop()
    return None


def _wheel_link(prefix, toolkit):
    """Some CUDA wheels ship only the versioned shared library."""
    versioned = _runtime(toolkit)
    if (not versioned or not toolkit.is_relative_to(prefix)
            or not ((prefix / "pyvenv.cfg").is_file() or (prefix / "conda-meta").is_dir())
            or not os.access(prefix, os.W_OK)):
        return None
    links = prefix / f".skydivelight-links-{toolkit.name}"
    links.mkdir(mode=0o700, exist_ok=True)
    if links.is_symlink() or links.stat().st_uid != os.getuid() or links.stat().st_mode & 0o022:
        raise ValueError("Expected a private CUDA link directory inside the environment")
    link = links / "libcudart.so"
    try:
        link.symlink_to(versioned.resolve())
    except FileExistsError:
        if not link.is_symlink() or link.resolve() != versioned.resolve():
            raise ValueError(f"Unexpected CUDA runtime link at {link}")
    return links


def _wheel_toolkit(prefix):
    candidates = [p for p in (prefix / "lib").glob("python*/site-packages/nvidia/cu*")
                  if (p / "bin/nvcc").is_file() and (p / "include/cuda_runtime.h").is_file()
                  and _runtime(p)]
    if len(candidates) < 2:
        return next(iter(candidates), None)
    # Match the wheel to this environment's PyTorch build without importing CUDA.
    for path in candidates:
        version = path.parents[1] / "torch/version.py"
        try:
            source = version.read_text(encoding="utf8")
        except OSError:
            continue
        major = re.search(r"""(?m)^cuda(?:\s*:[^=]*)?\s*=\s*['"](\d+)\.""", source)
        if major and path.name == "cu" + major[1]:
            return path
    return None


def runtime_env(executable, environ):
    """Set up only this child. Prefer an operator's toolkit to a wheel installation."""
    env = dict(environ)
    prefix = Path(executable).absolute().parent.parent
    _search_path(env, "PATH", prefix / "bin", first=True)
    home = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    compiler = shutil.which("nvcc", path=env["PATH"])
    if home:
        toolkit = Path(home)
    elif compiler:
        toolkit = Path(compiler).resolve().parent.parent
    else:
        toolkit = _wheel_toolkit(prefix)
    if not toolkit or not os.access(toolkit / "bin/nvcc", os.X_OK):
        print("CUDA compiler not found. Prebuilt kernels can still run. "
              "For JIT builds check CUDA_HOME and PATH.", file=sys.stderr, flush=True)
        return env

    env["CUDA_HOME"] = str(toolkit)
    _search_path(env, "PATH", toolkit / "bin", first=True)
    libs = [p for p in (toolkit / "lib64", toolkit / "lib") if p.is_dir()]
    # Driver mounts can be in the dynamic loader's path but absent from the linker's.
    drivers = [Path(p) for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
               if os.path.isabs(p) and (Path(p) / "libcuda.so").is_file()]
    if libs:
        _search_path(env, "LD_LIBRARY_PATH", *libs)
    if not any((p / "libcudart.so").exists() for p in libs):
        links = _wheel_link(prefix, toolkit)
        if links:
            libs.insert(0, links)
    if libs or drivers:
        _search_path(env, "LIBRARY_PATH", *libs, *drivers)
    print("CUDA compiler detected. First launch may download and compile kernels. "
          "Wait for service readiness.", file=sys.stderr, flush=True)
    return env
