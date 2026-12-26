"""Capture targets and physical geometry. No display query until explicitly called."""

from __future__ import annotations

import ctypes as ct
import sys
from contextlib import contextmanager
from ctypes import wintypes as wt
from dataclasses import dataclass

from client import Rect


@dataclass(frozen=True, slots=True)
class Window:
    hwnd: int

    def __post_init__(self):
        _validate(self.hwnd)


@dataclass(frozen=True, slots=True)
class Monitor:
    hmonitor: int

    def __post_init__(self):
        _validate(self.hmonitor)


@dataclass(frozen=True, slots=True)
class FullDesktop:
    """Explicit authorization for all monitors. Never inferred from a missing target."""


Target = Window | Monitor | FullDesktop


def _validate(value):
    if type(value) is not int or not 0 < value < (1 << 64):
        raise ValueError("invalid Windows handle")


def _user32():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise OSError("requires 64-bit Windows")
    return ct.WinDLL("user32", use_last_error=True)


@contextmanager
def physical_pixels():
    set_context = _user32().SetThreadDpiAwarenessContext
    set_context.argtypes = [ct.c_void_p]
    set_context.restype = ct.c_void_p
    old = set_context(-4)  # PER_MONITOR_AWARE_V2 on this worker only.
    if not old:
        raise ct.WinError(ct.get_last_error())
    try:
        yield
    finally:
        set_context(old)


def window_owner(window: Window) -> tuple[int, int]:
    user = _user32()
    pid = wt.DWORD()
    for fn in (user.GetDesktopWindow, user.GetShellWindow):
        fn.restype = wt.HWND
        if fn() == window.hwnd:
            raise PermissionError("desktop and shell windows require an explicit display target")
    tid = user.GetWindowThreadProcessId(wt.HWND(window.hwnd), ct.byref(pid))
    if not pid.value or not tid:
        raise OSError("window no longer exists")
    return pid.value, tid


def _rect(value):
    return value.left, value.top, value.right, value.bottom


def monitors() -> tuple[tuple[Monitor, Rect], ...]:
    user = _user32()
    found = []

    @ct.WINFUNCTYPE(wt.BOOL, wt.HANDLE, wt.HDC, ct.POINTER(wt.RECT), wt.LPARAM)
    def add(handle, _dc, bounds, _param):
        found.append((Monitor(handle), _rect(bounds.contents)))
        return True

    with physical_pixels():
        if not user.EnumDisplayMonitors(None, None, add, 0) or not found:
            raise OSError("cannot enumerate monitors")
    return tuple(sorted(found, key=lambda x: (x[1][:2] != (0, 0), x[1], x[0].hmonitor)))


def monitor_rects() -> tuple[Rect, ...]:
    return tuple(rect for _, rect in monitors())


def current_rect(target: Target) -> Rect:
    if isinstance(target, Window):
        window_owner(target)
        bounds = wt.RECT()
        with physical_pixels():
            hr = ct.WinDLL("dwmapi").DwmGetWindowAttribute(
                wt.HWND(target.hwnd), 9, ct.byref(bounds), ct.sizeof(bounds)
            )
        if hr:
            raise OSError(f"DWM window bounds unavailable (0x{hr & 0xffffffff:08x})")
        return _rect(bounds)
    if isinstance(target, Monitor):
        for display, bounds in monitors():
            if display == target:
                return bounds
        raise OSError("monitor no longer exists")
    if isinstance(target, FullDesktop):
        left, top, right, bottom = zip(*monitor_rects())
        return min(left), min(top), max(right), max(bottom)
    raise TypeError("an explicit Windows target is required")


def validate_capture_bounds(monitors, *, full_desktop=True):
    """Match WGC texture limits and the bounded, tiled virtual desktop reader."""
    if not monitors or any(r <= l or b <= t for l, t, r, b in monitors):
        raise ValueError("invalid capture layout")
    left, top, right, bottom = zip(*monitors)
    width, height = max(right) - min(left), max(bottom) - min(top)
    limit = 65536 if full_desktop else 16384
    if max(width, height) > limit or width * height > 16384 ** 2:
        raise ValueError("capture layout exceeds native limits")
