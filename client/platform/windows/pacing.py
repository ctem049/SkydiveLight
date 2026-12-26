"""Optional per-worker high-resolution waits. No process or system timer tuning."""

import sys

from . import bind_api


def precision_waiter():
    if sys.platform != "win32":
        return None
    try:
        return _WinWaiter()
    except (AttributeError, OSError):
        # Windows versions without high-resolution waitable timers use the
        # condition-variable fallback. Never busy-spin while a key is held.
        return None


class _WinWaiter:
    def __init__(self):
        import ctypes as c
        from ctypes.wintypes import BOOL, DWORD, HANDLE

        dll = c.WinDLL("kernel32", use_last_error=True)

        close = bind_api(dll, "CloseHandle", BOOL, HANDLE)
        timer = bind_api(dll, "CreateWaitableTimerExW", HANDLE, c.c_void_p, c.c_wchar_p, DWORD, DWORD)
        event = bind_api(dll, "CreateEventW", HANDLE, c.c_void_p, BOOL, BOOL, c.c_wchar_p)
        self._set = bind_api(dll, "SetEvent", BOOL, HANDLE)
        self._wait = bind_api(
            dll, "WaitForMultipleObjects", DWORD, DWORD, c.POINTER(HANDLE), BOOL, DWORD
        )
        self._arm = bind_api(
            dll, "SetWaitableTimer",
            BOOL,
            HANDLE,
            c.POINTER(c.c_int64),
            c.c_long,
            c.c_void_p,
            c.c_void_p,
            BOOL,
        )
        self._close = close
        self.delay = c.c_int64()
        # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION. TIMER_MODIFY_STATE | SYNCHRONIZE.
        t = timer(None, None, 2, 0x100002)
        if not t:
            raise c.WinError(c.get_last_error())
        e = event(None, False, False, None)
        if not e:
            close(t)
            raise c.WinError(c.get_last_error())
        self.handles = (HANDLE * 2)(e, t)

    def arm(self, seconds):
        self.delay.value = -max(1, round(seconds * 10_000_000))
        return bool(self._arm(self.handles[1], self.delay, 0, None, None, False))

    def wake(self):
        self._set(self.handles[0])

    def wait(self):
        # The timer is armed for at most 8 ms. Bound the fallback on kernel error.
        return self._wait(2, self.handles, False, 32) in (0, 1)

    def close(self):
        for h in self.handles:
            self._close(h)
