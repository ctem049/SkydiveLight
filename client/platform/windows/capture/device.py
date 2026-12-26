"""Small ctypes boundary. Each stream lives on its own native worker thread."""

from __future__ import annotations

import atexit
import ctypes as ct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
import sys
from ctypes import wintypes as wt
from pathlib import Path

from client.capture import BLOCK_BYTES, BgraFrame, PcmBlock

from .geometry import FullDesktop, Monitor, Window, current_rect, monitors, physical_pixels, window_owner

_ENDPOINT = ct.CFUNCTYPE(ct.c_int, ct.c_wchar_p, ct.c_wchar_p, ct.c_int)
_EMIT = ct.CFUNCTYPE(
    ct.c_int, ct.c_uint64, ct.c_int64, ct.c_uint, ct.c_uint,
    ct.POINTER(wt.RECT), ct.c_void_p, ct.c_uint,
)


_mta_lock = Lock()
_mta_cookie = None
_last_close = 0.0


def _retain_runtime():
    """WGC posts asynchronous compositor cleanup after session.Close returns.

    Keep one COM MTA lease per process, never a session, texture or open device.
    Tearing down the last MTA with callbacks still draining can unload WinRT
    code under a compositor worker. Release the lease only at process shutdown.
    """
    global _mta_cookie
    with _mta_lock:
        if _mta_cookie is not None:
            return
        com = ct.WinDLL("ole32")
        cookie = ct.c_void_p()
        if com.CoIncrementMTAUsage(ct.byref(cookie)) < 0:
            raise OSError("cannot retain the Windows capture runtime")
        _mta_cookie = cookie

        @atexit.register
        def release():
            # Only very short-lived processes can exit directly after closing
            # a session. Never put this grace period in the device stop path.
            remaining = _last_close + 0.5 - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            com.CoDecrementMTAUsage(cookie)


def _native_error(name, result):
    code = result & 0xffffffff
    message = f"{name} failed (HRESULT 0x{code:08x})"
    # Only device loss, WGC timeout or a temporary GDI error. Never retarget an HWND,
    # revive revoked capture, or interpret a display change as device loss.
    if ((name in ("skydivelight_video", "skydivelight_monitor_excluding") and code in (0x887A0005, 0x887A0007, 0x800705B4))
            or (name == "skydivelight_desktop" and code in (0x800700AA, 0x800704D5, 0x80070015))):
        from client.platform import TransientCaptureError
        error = TransientCaptureError(message)
    else:
        error = OSError(message)
    error.hresult = code
    return error


def _run(fn, args, stop, deliver):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.restype = wt.HANDLE
    cancel = kernel.CreateEventW(None, True, False, None)
    if not cancel:
        raise ct.WinError(ct.get_last_error())
    errors = []

    @_EMIT
    def callback(*values):
        # ctypes would otherwise log and ignore callback exceptions.
        try:
            if stop.is_set():
                return 0
            deliver(*values)
            return int(not stop.is_set())
        except BaseException as exc:
            errors.append(exc)
            return 0

    try:
        with stop.interrupt(lambda: kernel.SetEvent(wt.HANDLE(cancel))):
            if stop.is_set():
                return
            result = fn(*args, wt.HANDLE(cancel), callback)
        if errors:
            raise errors[0]
        if result < 0:
            raise _native_error(fn.__name__, result)
    finally:
        kernel.CloseHandle(wt.HANDLE(cancel))


@dataclass(frozen=True, slots=True)
class Microphone:
    endpoint_id: str
    name: str
    default: bool


def _required(lib, name):
    # Check only the requested stream. Never switch a configured DLL or capture target.
    try:
        return getattr(lib, name)
    except AttributeError as exc:
        raise OSError(f"Missing {name}. Rebuild skydivelight_capture.dll for this client "
                      "and update client.capture_library.") from exc


def _endpoints(lib, default_only):
    found = []

    @_ENDPOINT
    def add(endpoint_id, name, default):
        found.append(Microphone(endpoint_id, name, bool(default)))
        return 1

    result = _required(lib, "skydivelight_microphones")(int(default_only), add)
    if result < 0:
        raise OSError(f"capture endpoints unavailable (HRESULT 0x{result & 0xffffffff:08x})")
    return tuple(found)


def worker_microphones(*, dll=None) -> tuple[Microphone, ...]:
    """Run only on a dedicated worker without an existing COM apartment."""
    return _endpoints(NativeDevice(None, dll)._load(), False)


def microphones(*, dll=None) -> tuple[Microphone, ...]:
    """Explicit local device picker only. Never send endpoint metadata to a peer."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        # Dedicated MTA worker, even if the caller already owns a GUI STA.
        return pool.submit(worker_microphones, dll=dll).result()


def capture_path(dll=None):
    if dll:
        return Path(dll).resolve()
    packaged = Path(__file__).with_name("skydivelight_capture.dll")
    return (packaged if packaged.is_file() else
            Path(__file__).resolve().parents[4] / "build/windows-capture/Release/skydivelight_capture.dll")


class NativeDevice:
    def __init__(self, target, dll, endpoint_id=None, overlay_hwnd=None):
        if overlay_hwnd is not None and (type(overlay_hwnd) is not int or not 0 < overlay_hwnd < 2**64):
            raise ValueError("invalid overlay window")
        self.overlay_hwnd = overlay_hwnd
        if endpoint_id is not None and (
            type(endpoint_id) is not str or not endpoint_id or "\0" in endpoint_id
        ):
            raise ValueError("invalid microphone endpoint id")
        self.endpoint_id = endpoint_id
        self.path = capture_path(dll)
        # Pin exactly the object selected at authorization. No screenshots, COM
        # session, input or audio device are opened by this metadata lookup.
        if isinstance(target, Window):
            self.owner = window_owner(target)
        elif isinstance(target, Monitor):
            self.rect = current_rect(target)
        elif isinstance(target, FullDesktop):
            self.layout = monitors()

    def minimized(self, target):
        if not isinstance(target, Window):
            return False
        return bool(ct.windll.user32.IsIconic(wt.HWND(target.hwnd)))

    def _load(self):
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise OSError("requires 64-bit Windows")
        if not self.path.is_file():
            raise FileNotFoundError("build skydivelight_capture.dll or pass its full path with dll=")
        return ct.CDLL(str(self.path))

    def video(self, target, fps, stop, emit):
        def frame(seq, ns, w, h, rect, data, size):
            r = rect.contents
            if (size != w * h * 4 or w != r.right - r.left or h != r.bottom - r.top):
                raise ValueError("native frame size mismatch")
            if isinstance(target, FullDesktop) and monitors() != self.layout:
                raise OSError("display layout changed")
            raw = BgraFrame(ct.string_at(data, size), (r.left, r.top, r.right, r.bottom))
            emit(seq, ns, raw)

        with physical_pixels():
            lib = self._load()
            actual = target
            if isinstance(target, FullDesktop):
                if monitors() != self.layout:
                    raise OSError("display layout changed")
                _, (x, y, right, bottom) = self.layout[0]
                if len(self.layout) > 1 or max(right - x, bottom - y) > 16384:
                    n = len(self.layout)
                    rects = (wt.RECT * n)(*(wt.RECT(*r) for _, r in self.layout))
                    return _run(_required(lib, "skydivelight_desktop"), (rects, n, fps), stop, frame)
                actual = self.layout[0][0]
            if isinstance(actual, Window):
                args = 1, wt.HWND(actual.hwnd), *self.owner, fps
            elif isinstance(actual, Monitor):
                if isinstance(target, Monitor) and current_rect(actual) != self.rect:
                    raise OSError("monitor geometry changed")
                args = 2, wt.HANDLE(actual.hmonitor), 0, 0, fps
            else:
                raise ValueError("capture requires an explicit target")
            global _last_close
            _retain_runtime()
            try:
                if self.overlay_hwnd and isinstance(actual, Monitor):
                    # Old DLLs keep the canvas globally protected. Never retry a
                    # failed filtered stream with an unfiltered capture function.
                    filtered = getattr(lib, "skydivelight_monitor_excluding", None)
                    if filtered is not None:
                        return _run(filtered, (args[1], wt.HWND(self.overlay_hwnd), fps), stop, frame)
                _run(_required(lib, "skydivelight_video"), args, stop, frame)
            finally:
                _last_close = time.perf_counter()

    def audio(self, stop, emit):
        def block(seq, ns, flags, _h, _rect, data, size):
            if size != BLOCK_BYTES:
                raise ValueError("native audio packet size mismatch")
            emit(seq, ns, PcmBlock(ct.string_at(data, size), seq, flags))

        lib = self._load()
        if stop.is_set():
            return
        if self.endpoint_id is None:
            preferred, = _endpoints(lib, True)
            if not preferred.default or not preferred.endpoint_id:
                raise OSError("no default microphone")
            self.endpoint_id = preferred.endpoint_id
        # After the initial choice even a failed open must not silently retarget.
        if not stop.is_set():
            _run(_required(lib, "skydivelight_audio_for"), (ct.c_wchar_p(self.endpoint_id),), stop, block)
