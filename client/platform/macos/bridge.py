"""Minimal C ABI. Loading the library alone opens no device."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import sys
from threading import Event, Thread

Notify = c.CFUNCTYPE(None, c.c_int32)
Endpoint = c.CFUNCTYPE(None, c.c_char_p, c.c_char_p)


def library_path(name):
    folder = (Path(sys._MEIPASS) if getattr(sys, "frozen", False)
              else Path(__file__).resolve().parents[3] / "build/macos")
    return folder / name


@lru_cache(maxsize=1)
def native():
    if sys.platform != "darwin":
        raise OSError("skydivelight requires macOS")
    lib = c.CDLL(str(library_path("skydivelight_native.dylib")))
    ptr, i = c.c_void_p, c.c_int32
    for name, result, *args in (
        ("video", ptr, c.c_uint32, i, i, i, i, i),
        ("audio", ptr, c.c_char_p),
        ("audio_permission", i, i),
        ("audio_status", i),
        ("accessibility", i, i),
        ("microphones", None, Endpoint),
        ("display_uuid", i, c.c_uint32, c.c_char_p),
        ("focused_frame", i, i, c.POINTER(i)),
        ("raise_window", i, i, c.POINTER(i)),
        ("clock", c.c_uint64),
        ("read_at", c.c_int64, ptr, ptr, c.c_ssize_t, c.POINTER(c.c_uint64)),
        ("close", None, ptr),
        ("controls", ptr, c.c_int64, i, c.POINTER(i), Notify),
        ("unregister", None, ptr),
    ):
        fn = getattr(lib, "skydivelight_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


def focused_frame(pid):
    rect = (c.c_int32 * 4)()
    if native().skydivelight_focused_frame(pid, rect):
        return tuple(rect)


def raise_window(surface):
    return bool(native().skydivelight_raise_window(surface.pid, (c.c_int32 * 4)(*surface.bounds)))


def display_uuid(identifier):
    buf = c.create_string_buffer(37)
    if native().skydivelight_display_uuid(identifier, buf):
        return buf.value.decode("ascii")


def microphones():
    rows = []

    @Endpoint
    def append(key, name):
        rows.append((key.decode(), name.decode(errors="replace")))

    native().skydivelight_microphones(append)
    return tuple(rows)


class Controls:
    def __init__(self, emit, *, manual, marker, registered=None, validate=None):
        self.handle = None
        self.mask = c.c_int32()
        self.stopped = Event()
        self.manual, self.marker, self.registered = manual, marker, registered
        self.validate, self.monitor = validate, None

        @Notify
        def notify(index):
            if not self.stopped.is_set():
                try:
                    emit(("pause", "resume", "revoke", "toggle_audio", "manual", "handoff")[index - 1])
                except Exception:
                    emit("revoke")
        self.notify = notify

    def _watch(self):
        # No media or asyncio progress is needed to revoke a vanished selection.
        from objc import autorelease_pool
        while not self.stopped.wait(.15):
            try:
                with autorelease_pool():
                    self.validate()
            except Exception:
                self.notify(3)
                return

    def start(self):
        if self.validate:
            self.validate()
        self.handle = native().skydivelight_controls(self.marker, self.manual, c.byref(self.mask), self.notify)
        if not self.handle:
            raise PermissionError("local emergency shortcut or input monitoring unavailable")
        if self.registered:
            self.registered(self.mask.value)
        if self.validate:
            self.monitor = Thread(target=self._watch, name="skydivelight_target", daemon=True)
            self.monitor.start()

    def stop(self):
        self.stopped.set()

    def close(self):
        self.stop()
        if self.handle:
            native().skydivelight_unregister(self.handle)
            self.handle = None
        if self.monitor:
            self.monitor.join(timeout=1)
            self.monitor = None
