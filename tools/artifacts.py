"""Verified native downloads for the source installer. Never run package scripts."""
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "taintaintainu/skydivelight"


def verify(path, digest):
    with path.open("rb") as stream:
        algorithm = {64: "sha256", 128: "sha512"}[len(digest)]
        if hashlib.file_digest(stream, algorithm).hexdigest() != digest:
            raise ValueError(f"Unexpected {algorithm.upper()} for {path.name}. Check the release and checkout version.")


def download(url, dest, digest):
    """Write only to a fresh staging path. Retry transport errors, never a digest failure."""
    pending = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as source, pending.open("wb") as out:
                shutil.copyfileobj(source, out)
                announced = source.getheader("Content-Length") if hasattr(source, "getheader") else None
                if announced is not None and out.tell() != int(announced):
                    raise ConnectionError(f"Incomplete download of {dest.name}")
            break
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
        time.sleep(attempt + 1)
    verify(pending, digest)
    pending.replace(dest)


@dataclass(frozen=True)
class ReleaseAsset:
    tag: str
    name: str
    sha256: str

    @property
    def local(self):
        return ROOT / "dist" / self.tag / self.name

    @property
    def url(self):
        return f"https://github.com/{REPO}/releases/download/{self.tag}/{self.name}"

    def fetch(self, folder):
        if self.local.is_file():
            verify(self.local, self.sha256)
            return self.local
        path = folder / self.name
        try:
            download(self.url, path, self.sha256)
        except HTTPError as exc:
            if exc.code not in (401, 403, 404):
                raise ValueError(f"Download {self.name} failed (HTTP {exc.code}). Check release access.") from exc
            self._private_download(path)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if not shutil.which("gh"):
                raise ValueError(f"Cannot reach GitHub. Check TLS and network or place "
                                 f"{self.name} in dist/{self.tag}/.") from exc
            self._private_download(path)
        return path

    def _private_download(self, path):
        # gh handles authentication and redirects. No token is passed to a download URL.
        gh = shutil.which("gh")
        if gh:
            command = [gh, "release", "download", self.tag, "--repo", REPO, "--pattern", self.name,
                       "--dir", str(path.parent)]
            try:
                result = subprocess.run(command, env={**os.environ, "GH_HOST": "github.com",
                                                       "GH_PROMPT_DISABLED": "1"}, timeout=90)
            except subprocess.TimeoutExpired as error:
                raise ValueError("GitHub CLI timed out. Check release access.") from error
            if result.returncode == 0:
                verify(path, self.sha256)
                return
        raise ValueError(f"Cannot access {REPO} release {self.tag}. Sign in with gh auth login "
                         f"or place {self.name} in dist/{self.tag}/.")
