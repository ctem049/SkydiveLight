"""Finder bundle entry point. Never load configuration from the working directory."""
from pathlib import Path
import json
import ssl
import sys

from client.platform.macos.bridge import library_path
from deployment.config import load
from deployment.macos.connection import ConnectionManager


def read_config(path):
    return with_library(load(path))


def with_library(config):
    rtc = {"library": str(library_path("libdatachannel.dylib")), **config.get("rtc", {})}
    return {**config, "rtc": rtc}


def launch(config, path=None):
    from client.app.macos.panel import run
    run(with_library(config) if config is not None else None, ConnectionManager, read_config, path=path)


def self_check():
    """Exercise frozen dependencies without opening the user's config or any devices."""
    from client.app.macos.panel import Panel
    from client.media.av import AvEncoder
    from client.platform.macos.bridge import native
    from transport._native import check_library

    ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if not native().skydivelight_clock() or not Panel:
        raise RuntimeError("macOS client dependencies unavailable")
    return dict(rtc_symbols=check_library(str(library_path("libdatachannel.dylib"))),
                **AvEncoder().check_media())


def main():
    if sys.argv[1:] == ["--self-check"]:
        print(json.dumps(self_check()))
        return
    if sys.argv[1:] == ["--check-tls"]:
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return
    from client.app.macos.choices import Choices
    saved = Choices()
    if saved.direct:
        return launch(None)
    path = saved.startup_path()
    if path is None:
        path = Path.home() / ".skydivelight" / "client.toml"
        try:
            path.lstat()
        except FileNotFoundError:
            return launch(None)
        except OSError:
            pass  # The panel handles unreadable files and offers explicit recovery.
    # Load the file inside the panel, where a bad configuration can be replaced.
    launch(None, path)


if __name__ == "__main__":
    main()
