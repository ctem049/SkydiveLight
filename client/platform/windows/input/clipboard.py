"""Grant-local clipboard transaction. Never convert the user's clipboard to Python text."""

import ctypes as C
from time import sleep

from client.input import Uncertain
from .. import bind_api
from .native import HANDLE, INT, UINT


TEXT, OEMTEXT, UNICODETEXT, LOCALE = 1, 7, 13, 16
PLAIN = frozenset((TEXT, OEMTEXT, UNICODETEXT, LOCALE))
MAX_FORMAT = 4 * 1024 * 1024


class Unsupported(Exception):
    """No replacement occurred. The caller may still type via Unicode."""


class Clipboard:
    """Preallocate replacement and backup handles before making any destructive change."""

    before_replace = None

    def __init__(self, user):
        k = C.WinDLL("kernel32", use_last_error=True)
        self.create = bind_api(user, "CreateWindowExW", HANDLE, UINT, C.c_wchar_p, C.c_wchar_p,
                               UINT, INT, INT, INT, INT, HANDLE, HANDLE, HANDLE, HANDLE)
        self.destroy = bind_api(user, "DestroyWindow", INT, HANDLE)
        self.open = bind_api(user, "OpenClipboard", INT, HANDLE)
        self.close = bind_api(user, "CloseClipboard", INT)
        self.first = bind_api(user, "EnumClipboardFormats", UINT, UINT)
        self.empty = bind_api(user, "EmptyClipboard", INT)
        self.owner = bind_api(user, "GetClipboardOwner", HANDLE)
        self.sequence = bind_api(user, "GetClipboardSequenceNumber", UINT)
        self.read = bind_api(user, "GetClipboardData", HANDLE, UINT)
        self.write = bind_api(user, "SetClipboardData", HANDLE, UINT, HANDLE)
        self.register = bind_api(user, "RegisterClipboardFormatW", UINT, C.c_wchar_p)
        self.allocate = bind_api(k, "GlobalAlloc", HANDLE, UINT, C.c_size_t)
        self.size = bind_api(k, "GlobalSize", C.c_size_t, HANDLE)
        self.lock = bind_api(k, "GlobalLock", HANDLE, HANDLE)
        self.unlock = bind_api(k, "GlobalUnlock", INT, HANDLE)
        self.free = bind_api(k, "GlobalFree", HANDLE, HANDLE)
        self.pending = {}  # Only local HGLOBAL handles, dropped on transfer or exit.
        self.saved = []

    def __enter__(self):
        self.window = self.create(0, "STATIC", "", 0, 0, 0, 0, 0, -3, None, None, None)
        return self

    def __exit__(self, *exc):
        for memory, size in self.pending.items():
            ptr = self.lock(memory)
            if ptr:
                C.memset(ptr, 0, size)
                self.unlock(memory)
            self.free(memory)
        self.pending.clear()
        self.saved.clear()
        if self.window:
            self.destroy(self.window)

    def _copy(self, code, source, size):
        if not code:
            raise Unsupported
        memory = self.allocate(0x42, size)  # GMEM_MOVEABLE | GMEM_ZEROINIT
        if not memory:
            raise Unsupported
        self.pending[memory] = size
        pointer = self.lock(memory)
        if not pointer:
            raise Unsupported
        try:
            C.memmove(pointer, source, size)
        finally:
            self.unlock(memory)
        return code, memory

    def _next(self, code):
        C.set_last_error(0)
        result = self.first(code)
        if not result and C.get_last_error():
            raise Unsupported
        return result

    def _snapshot(self):
        formats = []
        code = 0
        while (code := self._next(code)):
            if code not in PLAIN or code in formats:
                raise Unsupported
            formats.append(code)
        if formats and UNICODETEXT not in formats:
            raise Unsupported
        # The whole format set is accepted before requesting even a single handle.
        for code in formats:
            source = self.read(code)
            size = self.size(source) if source else 0
            if not 0 < size <= MAX_FORMAT:
                raise Unsupported
            ptr = self.lock(source)
            if not ptr:
                raise Unsupported
            try:
                self.saved.append(self._copy(code, ptr, size))
            finally:
                self.unlock(source)

    def _publish(self, entries):
        for code, memory in entries:
            if not self.write(code, memory):
                raise Uncertain
            del self.pending[memory]  # Ownership has passed to Windows.

    def _replace(self, text):
        self._snapshot()
        replacement = [
            self._copy(self.register("ExcludeClipboardContentFromMonitorProcessing"), bytes(4), 4),
            self._copy(self.register("CanIncludeInClipboardHistory"), bytes(4), 4),
            self._copy(self.register("CanUploadToCloudClipboard"), bytes(4), 4),
        ]
        encoded = (text + "\0").encode("utf-16-le")
        replacement.append(self._copy(UNICODETEXT, encoded, len(encoded)))
        if self.before_replace:
            self.before_replace()
        if not self.empty():
            raise Unsupported
        try:
            self._publish(replacement)
        except Exception:
            # The original exclusive open still holds. No competing writer can enter.
            if self.owner() == self.window and self.empty():
                self._publish(self.saved)
            raise Uncertain from None

    def stage(self, text):
        if not self.window or not self.sequence() or not self.open(self.window):
            return None
        try:
            self._replace(text)
        except Unsupported:
            return None
        finally:
            self.close()
        token = self.sequence()
        if not token or self.owner() != self.window:
            raise Uncertain
        return token

    def owns(self, token):
        return self.owner() == self.window and self.sequence() == token

    def restore(self, token):
        for _ in range(20):
            if self.open(self.window):
                try:
                    if not self.owns(token):
                        raise Uncertain  # Never overwrite a newer copy.
                    if not self.empty():
                        raise Uncertain
                    self._publish(self.saved)
                    return
                finally:
                    self.close()
            sleep(0.005)
        raise Uncertain
