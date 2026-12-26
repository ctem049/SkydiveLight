"""Per-authorization local controls. Importing this module never opens a device."""

from collections.abc import Callable
from threading import Event, Lock, Thread, current_thread

from client.defaults import MANUAL_PRIORITY
from ._native import Hooks, Win32
from ._policy import Policy


__all__ = ["WindowsControls"]


class WindowsControls:
    """One instance per grant. The callback must gate locally and return promptly.

    start waits for all required hooks. stop is nonblocking even from on_event.
    Call close from the owning application to join after stop or revocation.
    """

    def __init__(self, on_event: Callable[[str], None], manual_priority: bool = MANUAL_PRIORITY, *,
                 on_injected: Callable[[str, int], None] | None = None, refresh_keyboard=None):
        if not callable(on_event) or not isinstance(manual_priority, bool):
            raise TypeError("Expected a local control callback and boolean manual_priority")
        if on_injected is not None and not callable(on_injected):
            raise TypeError("Expected a callback for injected markers")
        self._on_injected = on_injected
        self._refresh_keyboard = refresh_keyboard
        self._callback = on_event
        self._priority = manual_priority
        self._stopping = Event()
        self._ready = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._armed = False
        self._failure: str | None = None

    @property
    def failure(self) -> str | None:
        """A sanitized diagnostic. No raw device events or callback error details."""
        return self._failure

    def start(self) -> None:
        with self._lock:
            if self._thread is not None or self._stopping.is_set():
                raise RuntimeError("Windows controls require a fresh authorization")
            thread = Thread(target=self._run, name="WindowsControls")
            thread.start()
            self._thread = thread
        try:
            self._ready.wait()
        except BaseException:
            self.close()
            raise
        if not self._armed or self._stopping.is_set():
            self.close()
            raise RuntimeError(self._failure or "Windows controls stopped during startup")

    def stop(self) -> None:
        self._stopping.set()

    def close(self) -> None:
        self.stop()
        with self._lock:
            thread = self._thread
        if thread is not None:
            if thread is current_thread():
                raise RuntimeError("Use stop() from the control callback")
            thread.join()

    def _emit(self, kind: str) -> None:
        if self._stopping.is_set():
            return
        if kind != "revoke":
            self._callback(kind)
            return
        self.stop()
        try:
            self._callback(kind)
        except BaseException:
            # Do not retry a potentially half-applied terminal transition.
            self._failure = "Local Windows revocation callback failed"

    def _run(self) -> None:
        hooks = None
        try:
            hooks = Hooks(Win32(), Policy(self._emit, self._priority), self._stopping.is_set,
                          self._on_injected)
            hooks.open(self._priority)
            if self._stopping.is_set():
                return
            self._armed = True
            self._ready.set()
            hooks.run(self._refresh_keyboard)
        except BaseException:
            if self._armed:
                self._failure = "Local Windows controls failed, revoking authorization"
                self._emit("revoke")
            else:
                self._failure = "Unable to initialize local Windows controls"
        finally:
            self.stop()
            try:
                if hooks is not None:
                    hooks.close()
            except BaseException:
                self._failure = "Local Windows controls cleanup failed"
            finally:
                self._ready.set()
