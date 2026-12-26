"""Windows-only panel plumbing. No keyboard, mouse or media APIs."""

import ctypes as c
from ctypes import wintypes as w

from ...platform.windows import bind_api
from shared.protocol.preferences import MODELS, valid_model_id


_EVENT = r"Local\skydivelight.Panel.Wake"
_EXSTYLE = -20
_STYLE = -16
_FRAME = 0x00C00000 | 0x00040000  # WS_CAPTION | WS_THICKFRAME
_PASSIVE = 0x00080000 | 0x20 | 0x08000000  # LAYERED, TRANSPARENT, NOACTIVATE
_EXCLUDE = 0x11  # WDA_EXCLUDEFROMCAPTURE


class Windows:
    """Own the local wake event, and protect both top-level Tk wrappers."""

    expected_model = None

    def __init__(self, expected_model=None):
        self.expected_model = expected_model
        kernel = c.WinDLL("kernel32", use_last_error=True)
        user = c.WinDLL("user32", use_last_error=True)
        gdi = c.WinDLL("gdi32", use_last_error=True)
        self._create = bind_api(kernel, "CreateEventW", w.HANDLE, c.c_void_p, w.BOOL, w.BOOL, w.LPCWSTR)
        self._signal = bind_api(kernel, "SetEvent", w.BOOL, w.HANDLE)
        self._wait = bind_api(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
        self._close = bind_api(kernel, "CloseHandle", w.BOOL, w.HANDLE)
        self._root = bind_api(user, "GetAncestor", w.HWND, w.HWND, w.UINT)
        suffix = "PtrW" if c.sizeof(c.c_void_p) == 8 else "W"
        self._get = bind_api(user, "GetWindowLong" + suffix, c.c_ssize_t, w.HWND, c.c_int)
        self._set = bind_api(user, "SetWindowLong" + suffix, c.c_ssize_t, w.HWND, c.c_int, c.c_ssize_t)
        self._protect = bind_api(user, "SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD)
        self._read = bind_api(user, "GetWindowDisplayAffinity", w.BOOL, w.HWND, c.POINTER(w.DWORD))
        self._move = bind_api(user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, c.c_int, c.c_int,
                              c.c_int, c.c_int, w.UINT)
        self._rect = bind_api(user, "GetWindowRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
        self._foreground = bind_api(user, "GetForegroundWindow", w.HWND)
        self._monitor = bind_api(user, "MonitorFromWindow", w.HANDLE, w.HWND, w.DWORD)
        self._iconic = bind_api(user, "IsIconic", w.BOOL, w.HWND)
        self._visible = bind_api(user, "IsWindowVisible", w.BOOL, w.HWND)
        self._region = bind_api(gdi, "CreateRectRgn", w.HANDLE, c.c_int, c.c_int, c.c_int, c.c_int)
        self._round = bind_api(gdi, "CreateRoundRectRgn", w.HANDLE, *([c.c_int] * 6))
        self._combine = bind_api(gdi, "CombineRgn", c.c_int, w.HANDLE, w.HANDLE, w.HANDLE, c.c_int)
        self._delete = bind_api(gdi, "DeleteObject", w.BOOL, w.HANDLE)
        self._clip = bind_api(user, "SetWindowRgn", c.c_int, w.HWND, w.HANDLE, w.BOOL)

    def __enter__(self):
        # An auto-reset event wakes the existing UI. It can never grant permission.
        c.set_last_error(0)
        self._handle = self._create(None, False, False, _EVENT)
        if not self._handle:
            raise OSError("Could not register local panel")
        duplicate = c.get_last_error() == 183  # ERROR_ALREADY_EXISTS
        self._models = {}
        try:
            # Wake events can only bring the panel forward, never select a new grant.
            models = MODELS
            if self.expected_model is not None and self.expected_model not in models:
                if not valid_model_id(self.expected_model):
                    raise ValueError("invalid model wake event")
                models = (*models, self.expected_model)
            for model in models:
                if not duplicate or self.expected_model == model:
                    h = self._create(None, False, False, _EVENT + "." + model)
                    if not h:
                        raise OSError("Could not register model wake event")
                    self._models[model] = h
            if duplicate:
                if self.expected_model and not self._signal(self._models[self.expected_model]):
                    raise OSError("Could not notify local panel")
                if not self._signal(self._handle):
                    raise OSError("Could not wake local panel")
                return None
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for handle in self._models.values():
            self._close(handle)
        self._close(self._handle)

    def wake_requested(self) -> bool | str:
        generic = self._wait(self._handle, 0) == 0
        return next((m for m, h in self._models.items() if self._wait(h, 0) == 0), generic)

    def custom_frame(self, root):
        """Keep Tk's normal taskbar wrapper, system menu and minimize/restore lifecycle."""
        root.update_idletasks()
        hwnd = self._root(root.winfo_id(), 2)
        style = self._get(hwnd, _STYLE)
        if not hwnd or hwnd == root.winfo_id() or not style:
            return
        rect = w.RECT()
        if not self._rect(hwnd, c.byref(rect)):
            return
        self._set(hwnd, _STYLE, style & ~_FRAME)
        # FRAMECHANGED without activation or repositioning. Discard the old title's height.
        width = max(root.winfo_reqwidth(), rect.right - rect.left)
        fitted = self._move(hwnd, None, 0, 0, width, root.winfo_reqheight(), 0x36)
        if not fitted or self._get(hwnd, _STYLE) & _FRAME:
            self._set(hwnd, _STYLE, style)
            self._move(hwnd, None, 0, 0, 0, 0, 0x37)
            return
        frame = _ClientFrame(self, root, hwnd)
        root.bind("<Configure>", frame.shape, add="+")
        root.bind("<Motion>", frame.hover, add="+")
        root.bind("<ButtonPress-1>", frame.press, add="+")
        root.bind("<ButtonRelease-1>", frame.release, add="+")
        root.bind("<B1-Motion>", frame.move, add="+")
        root.bind("<Double-Button-1>", frame.zoom, add="+")
        frame.shape()

    def foreground_monitor(self):
        hwnd = self._foreground()
        return self._monitor(hwnd, 0) if hwnd else None

    def clip(self, widget, rects):
        """Restrict all strokes and labels to the union of authorized monitors."""
        region = self._region(0, 0, 0, 0)
        if not region:
            raise OSError("Cannot create clipping region")
        try:
            for rect in rects:
                part = self._region(*rect)
                if not part:
                    raise OSError("Cannot create monitor region")
                try:
                    if not self._combine(region, region, part, 2):  # RGN_OR
                        raise OSError("Cannot merge monitor regions")
                finally:
                    self._delete(part)
            hwnd = self._root(widget.winfo_id(), 2)
            if not hwnd or not self._clip(hwnd, region, True):
                raise OSError("Cannot restrict display to authorized regions")
            region = None  # ownership transferred to the OS
        finally:
            if region:
                self._delete(region)

    def active_window(self, hwnd) -> bool:
        return self._foreground() == hwnd and self._visible(hwnd) and not self._iconic(hwnd)

    def place(self, widget, bounds) -> None:
        # Negative coordinates are absolute here. Tk's "-x-y" is right/bottom relative.
        hwnd = self._root(widget.winfo_id(), 2)
        x, y, right, bottom = bounds
        actual = w.RECT()
        if (not hwnd or not self._move(hwnd, None, x, y, right - x, bottom - y, 0x14)
                or not self._rect(hwnd, c.byref(actual))
                or (actual.left, actual.top, actual.right, actual.bottom) != bounds):
            raise OSError("Could not place the protected display")  # NOACTIVATE | NOZORDER

    def exclude(self, widget, *, passive=False) -> int:
        # winfo_id is Tk's child. Affinity must be set on our top-level wrapper.
        hwnd = self._root(widget.winfo_id(), 2)  # GA_ROOT
        if not hwnd:
            raise OSError("No top-level window")
        if passive:
            style = self._get(hwnd, _EXSTYLE)
            self._set(hwnd, _EXSTYLE, style | _PASSIVE)
            if self._get(hwnd, _EXSTYLE) & _PASSIVE != _PASSIVE:
                raise OSError("Could not make the indicator click-through")
        affinity = w.DWORD()
        if not (self._protect(hwnd, _EXCLUDE) and self._read(hwnd, c.byref(affinity))
                and affinity.value == _EXCLUDE):
            raise OSError("Window capture exclusion is unavailable")
        return hwnd

    def recordable(self, hwnd) -> bool:
        affinity = w.DWORD()
        return bool(self._read(hwnd, c.byref(affinity)) and affinity.value == 0)


class _ClientFrame:
    """Handle only the launcher's own background. Never bind the passive overlay."""

    def __init__(self, windows, root, hwnd):
        self.win, self.root, self.hwnd = windows, root, hwnd
        self.edge = root.winfo_pixels("4p")
        self.diameter = root.winfo_pixels("24p")
        self.size = self.drag = None
        self.cursor = ""

    def shape(self, event=None):
        if event and event.widget is not self.root:
            return
        state = self.root.state()
        if state == "iconic":
            return
        w, h = self.root.winfo_width(), self.root.winfo_height()
        size = w, h, state == "zoomed"
        if size == self.size or min(w, h) <= 1:
            return
        self.size = size
        if size[2]:
            self.win._clip(self.hwnd, None, True)
            return
        region = self.win._round(0, 0, w + 1, h + 1, self.diameter, self.diameter)
        if not region or not self.win._clip(self.hwnd, region, True):
            if region:
                self.win._delete(region)
            self.win._clip(self.hwnd, None, True)  # Never retain a smaller page's clip.

    def _edges(self, event):
        def axis(distance, extent):
            return -1 if distance < self.edge else 1 if distance >= extent - self.edge else 0
        r = self.root
        if r.state() != "normal":
            return 0, 0
        return (axis(event.x_root - r.winfo_rootx(), r.winfo_width()),
                axis(event.y_root - r.winfo_rooty(), r.winfo_height()))

    def hover(self, event):
        x, y = self._edges(event)
        cursor = ("size_nw_se" if x == y else "size_ne_sw") if x and y else (
            "size_we" if x else "size_ns" if y else "")
        if cursor != self.cursor:
            self.root.configure(cursor=cursor)
            self.cursor = cursor

    def press(self, event):
        self.drag = None
        if self.root.state() != "normal" or event.widget.winfo_class() not in ("TFrame", "TLabel", "Tk"):
            return
        rect = w.RECT()
        if self.win._rect(self.hwnd, c.byref(rect)):
            self.drag = event.x_root, event.y_root, rect, self._edges(event)

    def move(self, event):
        if not self.drag:
            return
        x, y, rect, (sx, sy) = self.drag
        dx, dy = event.x_root - x, event.y_root - y
        if not sx and not sy:
            self.win._move(self.hwnd, None, rect.left + dx, rect.top + dy, 0, 0, 0x15)
            return
        width = max(self.root.winfo_reqwidth(), rect.right - rect.left + sx * dx)
        height = max(self.root.winfo_reqheight(), rect.bottom - rect.top + sy * dy)
        self.win._move(self.hwnd, None, rect.right - width if sx < 0 else rect.left,
                       rect.bottom - height if sy < 0 else rect.top, width, height, 0x14)

    def release(self, event):
        self.drag = None

    def zoom(self, event):
        self.drag = None
        if event.widget.winfo_class() in ("TFrame", "TLabel", "Tk"):
            self.root.state("normal" if self.root.state() == "zoomed" else "zoomed")
