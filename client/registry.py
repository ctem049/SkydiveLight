"""Lazy, trusted GUI bindings. A config file can select only a known platform."""
from types import MappingProxyType
from typing import Callable, NamedTuple

from shared.protocol.desktop import WINDOWS


class Installed(NamedTuple):
    preferences: Callable
    application: Callable


def _windows_options():
    from .app.windows.options import WindowsOptions
    return WindowsOptions


def _windows():
    from .app import run_panel
    from .app.public import VISIBLE
    from .application import DesktopApplication
    from .platform.windows.devices import WindowsDevices
    return DesktopApplication(WINDOWS.platform, WindowsDevices, run_panel,
                              preferences=_windows_options(), visible=VISIBLE)


INSTALLED = MappingProxyType({WINDOWS.platform: Installed(_windows_options, _windows)})
