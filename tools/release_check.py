"""Audit the staging tree and the two wheels. Never print file contents."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import tomllib
from urllib.parse import urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    rb"(?i)(?:[a-z]:[\\/]users[\\/]|/(?:home|gpfs|data\d+|root)/\w+/|\bh\d{3}_\d+\b|"
    rb"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2[0-9]|3[01]))(?:\.\d{1,3}){2}\b|"
    rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|"
    rb"\b(?:ghp_|github_pat_|sk-)[a-z0-9_-]{20,}|"
    rb"\b(?:https?|tcp|tls|skydivelight)://[^/\s]+:[^/\s]+@)")
BLOCKED = {".pem", ".key", ".crt", ".csr", ".pfx", ".p12", ".der", ".safetensors", ".gguf",
           ".log", ".jsonl", ".sqlite", ".sqlite3", ".wav", ".mp4", ".zip", ".tar", ".tgz"}
LOCAL = {"private", "secrets", "certs", "local", "traces", ".skydivelight"}


def templates():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))
    return {"deployment/" + name for name in project["tool"]["setuptools"]["package-data"]["deployment"]}


def check_example(config):
    """Templates may use loopback and reserved example names, never a site identity."""
    for field, value in config.items():
        if isinstance(value, dict):
            yield from check_example(value)
        elif field in {"lease", "version", "artifact_digest", "runtime_digest"} and value:
            yield "site identity in example"
        elif field in {"url", "host", "server_name"}:
            host = urlsplit(value).hostname if field == "url" else value
            if host not in {"localhost", "127.0.0.1", "::1"} and not (host or "").endswith(".invalid"):
                yield "deployment address in example"
        elif field == "trust_local_tokenizer" and value is not False:
            yield "model code must require local opt-in"


def errors(name, content, *, examples, tracked=None):
    path = PurePosixPath(name.lower())
    if (path.suffix in BLOCKED or path.name.startswith(".env") or ".env." in path.name
            or ".local." in path.name or path.name.endswith((".env", ".local"))
            or LOCAL.intersection(path.parts) or path.is_relative_to("docs/evidence")
            or path.is_relative_to("benchmarks") or path.is_relative_to("shared/review")
            or path.is_relative_to("shared/telemetry") or path.suffix == ".json"
            or (path.suffix == ".toml" and name not in examples | {"pyproject.toml", "inference/pyproject.toml"})):
        yield f"{name} private or unexpected file type"
    if PRIVATE.search(content):
        yield f"{name} private environment identifier or credential"
    if name in examples:
        for error in check_example(tomllib.loads(content.decode("utf8"))):
            yield f"{name} {error}"
    if tracked is not None and name.endswith(".md"):
        stem = PurePosixPath(name).stem.removesuffix(".zh-CN")
        refs = re.findall(r"\]\(([^)]+)\)", content.decode("utf8"))
        if not {stem + ".md", stem + ".zh-CN.md"}.issubset(refs):
            yield f"{name} missing English or Simplified Chinese navigation"
        for ref in refs:
            ref = ref.split("#")[0]
            if not ref or "://" in ref:
                continue
            item = (ROOT / name).parent / ref
            if not item.resolve().is_relative_to(ROOT):
                yield f"{name} link outside repository"
                continue
            target = item.resolve().relative_to(ROOT).as_posix()
            if target not in tracked and not any(p.startswith(target + "/") for p in tracked):
                yield f"{name} unresolved local documentation link"


def audit(directory=None):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    tracked = set(filter(None, paths))
    examples = templates()
    if not examples <= tracked:
        yield "missing deployment example"
    for name in sorted(tracked):
        yield from errors(name, (ROOT / name).read_bytes(), examples=examples, tracked=tracked)
    if directory is None:
        return
    for package in ("skydivelight", "skydivelight_inference"):
        candidates = list(directory.glob(package + "-*.whl"))
        if len(candidates) != 1:
            yield f"expected one wheel for {package}"
            continue
        with ZipFile(candidates[0]) as wheel:
            if not any(path.endswith("/licenses/LICENSE") for path in wheel.namelist()):
                yield f"{package} missing license"
            if package == "skydivelight" and not examples.issubset(wheel.namelist()):
                yield "desktop wheel missing deployment examples"
            if package == "skydivelight":
                expected = {name for name in tracked if name.startswith("transport/")
                            and name.endswith((".py", ".html"))}
                for missing in sorted(expected.difference(wheel.namelist())):
                    yield f"desktop wheel missing {missing}"
            for path in wheel.namelist():
                data = wheel.read(path)
                if not path.split("/")[0].endswith(".dist-info"):
                    if path not in tracked or data != (ROOT / path).read_bytes():
                        yield f"{path} unexpected or stale package file"
                yield from errors(path, data, examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="?", type=Path, help="Also verify both wheels in this directory")
    args = parser.parse_args()
    if subprocess.run(["git", "diff", "--quiet", "--"], cwd=ROOT).returncode:
        parser.error("Unstaged tracked changes. Stage the intended files or use a clean checkout.")
    problems = list(audit(args.wheels))
    for problem in problems:
        print(problem)
    if problems:
        raise SystemExit(1)
    print("Public files and local links checked." if args.wheels is None else
          "Public files, local links and both wheels checked.")
