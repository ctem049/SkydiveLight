"""Minimal Win32 binding. DLL loading and device access require an explicit start."""

import ctypes as c
import sys
from ctypes import wintypes as w
from typing import Callable

from .. import bind_api
from ._policy import CHECK_MS, Policy


class _Key(c.Structure):
    # Read only the existing hotkey fields and, for injected input only, dwExtraInfo.
    _fields_ = [("vk", c.c_uint32), ("_unused", c.c_uint32), ("flags", c.c_uint32),
                ("_time", c.c_uint32), ("extra", c.c_size_t)]


class _Mouse(c.Structure):
    # Skip the point. Use data only to identify X buttons.
    _fields_ = [("_unused", c.c_byte * 8), ("data", c.c_uint32), ("flags", c.c_uint32),
                ("_time", c.c_uint32), ("extra", c.c_size_t)]


class Win32:
    """Create on the owning thread. Win32 delivers low-level hooks via its message loop."""

    def __init__(self):
        if sys.platform != "win32":
            raise OSError("Windows controls require Windows")
        user = c.WinDLL("user32", use_last_error=True)
        kernel = c.WinDLL("kernel32", use_last_error=True)
        ptr, word, signed = c.c_void_p, c.c_size_t, c.c_ssize_t
        self.callback = c.WINFUNCTYPE(signed, c.c_int, word, signed)
        self.module = bind_api(kernel, "GetModuleHandleW", ptr, w.LPCWSTR)(None)
        if not self.module:
            raise c.WinError(c.get_last_error())
        self.install = bind_api(user, "SetWindowsHookExW", ptr, c.c_int, self.callback, ptr, w.DWORD)
        self.remove = bind_api(user, "UnhookWindowsHookEx", w.BOOL, ptr)
        self.forward = bind_api(user, "CallNextHookEx", signed, ptr, c.c_int, word, signed)
        self.key_state = bind_api(user, "GetAsyncKeyState", c.c_short, c.c_int)
        thread_id = bind_api(kernel, "GetCurrentThreadId", w.DWORD)()
        # Borrowed from the hook thread, never a newly opened input desktop.
        self._desktop = bind_api(user, "GetThreadDesktop", ptr, w.DWORD)(thread_id)
        self._info = bind_api(user, "GetUserObjectInformationW", w.BOOL, ptr, c.c_int,
                              ptr, w.DWORD, c.POINTER(w.DWORD))
        self.wait = bind_api(user, "MsgWaitForMultipleObjectsEx", w.DWORD, w.DWORD, ptr,
                             w.DWORD, w.DWORD, w.DWORD)
        self.peek = bind_api(user, "PeekMessageW", w.BOOL, c.POINTER(w.MSG), ptr,
                             w.UINT, w.UINT, w.UINT)

    def active_desktop(self) -> bool:
        active = w.BOOL()
        return bool(self._desktop and self._info(
            self._desktop, 6, c.byref(active), c.sizeof(active), None  # UOI_IO
        ) and active.value)

    def pump(self):
        # Sent messages dispatch the hooks. This thread owns no windows. Wake
        # periodically for idle handoff and stop even if there is no new input.
        result = self.wait(0, None, CHECK_MS, 0x04FF, 0x0004)  # QS_ALLINPUT, INPUTAVAILABLE
        if result not in (0, 258):  # WAIT_OBJECT_0, WAIT_TIMEOUT
            raise OSError("Windows control message wait failed")
        msg = w.MSG()
        if self.peek(c.byref(msg), None, 0, 0, 1) and msg.message == 0x0012:  # WM_QUIT
            raise OSError("Windows control thread received an unexpected quit")


class Hooks:
    """Keep callbacks alive through unregistration including partial startup."""

    def __init__(self, api: Win32, policy: Policy, stopping: Callable[[], bool],
                 on_injected: Callable[[str, int], None] | None = None):
        self.on_injected = on_injected
        self.api = api
        self.policy = policy
        self.stopping = stopping
        self._installed = []
        self._faulted = False

    def _install(self, kind: int, decode: Callable[[int, int], bool]) -> None:
        @self.api.callback
        def handler(code, message, address):
            # Never let ctypes print hook exceptions or propagate an arbitrary
            # return value. The pump converts callback failure to local revocation.
            try:
                if code == 0 and not self._faulted and not self.stopping() and decode(message, address):
                    return 1
                return self.api.forward(None, code, message, address)
            except BaseException:
                self._faulted = True
                return 0

        handle = self.api.install(kind, handler, self.api.module, 0)
        if not handle:
            raise OSError("Windows control hook registration failed")
        self._installed.append((handle, handler))

    def _injected(self, lane, packet):
        if self.on_injected is not None and not packet.flags & 2:
            try:
                self.on_injected(lane, packet.extra)
            except Exception:
                pass  # Optional measurements must not change control decisions.
        return False

    def _keyboard(self, message, address):
        packet = _Key.from_address(address)
        if packet.flags & 0x10:
            return self._injected("keyboard", packet)
        return self.policy.keyboard(message, packet.vk, packet.flags)

    def _mouse(self, message, address):
        packet = _Mouse.from_address(address)
        if packet.flags & 1:
            return self._injected("mouse", packet)
        button = packet.data >> 16 if message in (0x20B, 0x20C) else 0
        return self.policy.mouse(message, packet.flags, button)

    def _down(self, key: int) -> bool:
        return not self.stopping() and bool(self.api.key_state(key) & 0x8000)

    def open(self, priority: bool) -> None:
        if self.stopping():
            return
        self._install(13, self._keyboard)  # WH_KEYBOARD_LL
        if priority and not self.stopping():
            self._install(14, self._mouse)  # WH_MOUSE_LL
        if not self.stopping():
            if not self.api.active_desktop():
                raise OSError("Input desktop unavailable")
            self.policy.prime(self._down)
            if self._faulted or not self.api.active_desktop():
                raise OSError("Input desktop changed during authorization")

    def _refresh_keyboard(self):
        # Keep the policy (including held hotkeys) and the original mouse scope.
        # Register first so a failed install never silently removes local stop.
        old, _ = self._installed[0]
        self._install(13, self._keyboard)
        if not self.api.remove(old):
            # Windows may already have retired a slow low-level hook.
            if not isinstance(self.api, Win32) or c.get_last_error() != 1404:  # ERROR_INVALID_HOOK_HANDLE
                raise OSError("Windows keyboard hook replacement failed")
        self._installed[0] = self._installed.pop()

    def run(self, refresh_keyboard=None) -> None:
        while not self.stopping():
            self.api.pump()
            if self._faulted:
                raise RuntimeError("Windows control callback failed")
            if not self.stopping():
                self.policy.check(self._down, self.api.active_desktop)
            if not self.stopping() and refresh_keyboard is not None and refresh_keyboard.is_set():
                refresh_keyboard.clear()
                self._refresh_keyboard()

    def close(self) -> None:
        failed = False
        for handle, _ in reversed(self._installed):
            try:
                if not self.api.remove(handle):
                    failed = True
            except Exception:
                failed = True
        if failed:
            raise OSError("Windows control hook cleanup failed")
        self._installed.clear()
