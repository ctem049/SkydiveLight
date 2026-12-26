"""ctypes adapter for the authorized input thread. No hooks and no capture."""

import ctypes as C
import os

from client.input.contract import Refusal, Refused
from .. import bind_api
from .packets import Input


HANDLE, UINT, INT, PTR = C.c_void_p, C.c_uint32, C.c_int32, C.c_ssize_t


class Point(C.Structure):
    _fields_ = [("x", INT), ("y", INT)]


class Box(C.Structure):
    _fields_ = [("left", INT), ("top", INT), ("right", INT), ("bottom", INT)]

    def rect(self):
        return self.left, self.top, self.right, self.bottom


class Gui(C.Structure):
    _fields_ = [("size", UINT), ("flags", UINT), ("active", HANDLE), ("focus", HANDLE),
                ("capture", HANDLE), ("menu", HANDLE), ("move", HANDLE),
                ("caret", HANDLE), ("bounds", Box)]


class Native:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Windows input requires Windows")
        self.user = u = C.WinDLL("user32", use_last_error=True)
        self.cb = C.WINFUNCTYPE(INT, HANDLE, HANDLE, C.POINTER(Box), PTR)
        self.enum = bind_api(u, "EnumDisplayMonitors", INT, HANDLE, HANDLE, self.cb, PTR)
        self.dpi = bind_api(u, "SetThreadDpiAwarenessContext", HANDLE, HANDLE)
        self.foreground = bind_api(u, "GetForegroundWindow", HANDLE)
        self.identity = bind_api(u, "GetWindowThreadProcessId", UINT, HANDLE, C.POINTER(UINT))
        self.info = bind_api(u, "GetGUIThreadInfo", INT, UINT, C.POINTER(Gui))
        self.window_rect = bind_api(u, "GetWindowRect", INT, HANDLE, C.POINTER(Box))
        self.visible = bind_api(u, "IsWindowVisible", INT, HANDLE)
        self.minimized = bind_api(u, "IsIconic", INT, HANDLE)
        self.extended = bind_api(C.WinDLL("dwmapi"), "DwmGetWindowAttribute",
                                 INT, HANDLE, UINT, C.POINTER(Box), UINT)
        self.at = bind_api(u, "WindowFromPoint", HANDLE, Point)
        self.root = bind_api(u, "GetAncestor", HANDLE, HANDLE, UINT)
        self.position = bind_api(u, "GetPhysicalCursorPos", INT, C.POINTER(Point))
        self.async_state = bind_api(u, "GetAsyncKeyState", C.c_int16, INT)
        self.layout = bind_api(u, "GetKeyboardLayout", HANDLE, UINT)
        self.map = bind_api(u, "MapVirtualKeyExW", UINT, UINT, UINT, HANDLE)
        self.inject = bind_api(u, "SendInput", UINT, UINT, C.POINTER(Input), INT)
        self._class = bind_api(u, "GetClassNameW", INT, HANDLE, C.c_wchar_p, INT)
        self._message = bind_api(u, "SendMessageTimeoutW", PTR, HANDLE, UINT, C.c_size_t, PTR,
                                 UINT, UINT, C.POINTER(C.c_size_t))
        self._ready = False

    def screens(self):
        if not self._ready:
            # This worker owns no windows and never returns to an application thread.
            if not self.dpi(-4):
                raise Refused(Refusal.DPI_SETUP)
            self._ready = True
        result = []

        @self.cb
        def collect(monitor, dc, box, data):
            result.append(box.contents.rect())
            return 1

        if not self.enum(None, None, collect, 0) or not result:
            raise Refused(Refusal.SCREEN_QUERY)
        return tuple(sorted(result))

    def owner(self, hwnd):
        pid = UINT()
        tid = self.identity(hwnd, C.byref(pid))
        if not tid or not pid.value:
            raise Refused(Refusal.OWNER_QUERY)
        return tid, pid.value

    def focus(self):
        hwnd = self.foreground()
        if not hwnd:
            raise Refused(Refusal.NO_FOREGROUND)
        tid, pid = self.owner(hwnd)
        data = Gui(size=C.sizeof(Gui))
        if not self.info(tid, C.byref(data)):
            raise Refused(Refusal.FOCUS_QUERY)
        return hwnd, tid, pid, data.focus, data.capture

    def bounds(self, hwnd):
        if not self.visible(hwnd) or self.minimized(hwnd):
            raise Refused(Refusal.WINDOW_BOUNDS)
        box = Box()
        if not self.window_rect(hwnd, C.byref(box)):
            raise Refused(Refusal.WINDOW_BOUNDS)
        result = {box.rect()}
        if self.extended(hwnd, 9, C.byref(box), C.sizeof(Box)) == 0:
            result.add(box.rect())
        return result

    def cursor(self):
        point = Point()
        if not self.position(C.byref(point)):
            raise Refused(Refusal.CURSOR_QUERY)
        return point.x, point.y

    def hit(self, point):
        return self.at(Point(*point))

    def top(self, window):
        return self.root(window, 2)  # GA_ROOT

    def busy(self, vk):
        return bool(self.async_state(vk) & 0x8000)

    def scan(self, vk):
        thread, _ = self.owner(self.foreground())
        layout = self.layout(thread)
        if not layout:
            return 0  # Keep the logical key when no mapping is available.
        return self.map(vk, 4, layout)  # MAPVK_VK_TO_VSC_EX

    def send(self, *packets, permit):
        inputs = (Input * len(packets))(*packets)
        size, count = C.sizeof(Input), len(inputs)
        permit()
        return self.inject(count, inputs, size)

    def class_name(self, hwnd):
        name = C.create_unicode_buffer(128)
        return name.value if self._class(hwnd, name, len(name)) else ""

    def clipboard(self):
        from .clipboard import Clipboard
        return Clipboard(self.user)

    def paste_message(self, focus, *, permit):
        from client.input import Uncertain
        result = C.c_size_t()
        pointer = C.byref(result)
        permit()
        if not self._message(focus, 0x0302, 0, 0, 0x23, 120, pointer):
            raise Uncertain
