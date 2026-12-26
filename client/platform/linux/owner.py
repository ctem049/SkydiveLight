"""An allocation is an explicit local display plus a dedicated revocation pipe."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import select
import socket
import stat
from threading import Event, Lock, Thread


@dataclass(frozen=True, slots=True)
class Target:
    display: str
    width: int
    height: int

    def __post_init__(self):
        if not isinstance(self.display, str) or not re.fullmatch(r":(?:0|[1-9][0-9]{0,4})(?:\.0)?", self.display):
            raise ValueError("an explicit local display and screen zero are required")
        object.__setattr__(self, "display", self.display.removesuffix(".0"))
        if any(type(n) is not int or not 1 <= n <= 32767 for n in (self.width, self.height)):
            raise ValueError("invalid desktop dimensions")

    @property
    def rect(self):
        return 0, 0, self.width, self.height

    def identity(self):
        info = Path("/tmp/.X11-unix/X" + self.display[1:]).lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid not in (os.geteuid(), 0):
            raise PermissionError("untrusted local display")
        return info.st_dev, info.st_ino, info.st_uid


class OwnerStopped(PermissionError):
    """Explicit stop, including a byte or EOF on the owner's pipe."""


class Allocation:
    """One-shot ownership. A data byte or EOF from the local owner ends the grant."""

    def __init__(self, target, control_fd):
        self.target = target
        self._fd = control_fd
        self._address = self._watcher = self._identity = None
        self._lock, self.stopped = Lock(), Event()
        self._callback = self.failure = None

    def __enter__(self):
        if self._identity is not None or self.stopped.is_set():
            raise PermissionError("allocation cannot be reused")
        import fcntl
        if (not stat.S_ISFIFO(os.fstat(self._fd).st_mode)
                or fcntl.fcntl(self._fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
            raise PermissionError("dedicated read end of a revocation pipe required")
        self._identity = self.target.identity()
        guard = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Kernel-owned lock across processes, stable across display server restarts.
            guard.bind("\0skydivelight-x11-" + self.target.display[1:])
            self._address = guard
            self.check()
            self._watcher = Thread(target=self._watch, name="x11-owner", daemon=True)
            self._watcher.start()
            return self
        except BaseException:
            self._address = None
            guard.close()
            raise

    def check(self):
        if self._address is None or self.stopped.is_set():
            raise OwnerStopped("allocation is not live")
        # poll handles a high descriptor in long-lived supervisors and reports HUP/ERR.
        pending = select.poll()
        pending.register(self._fd, select.POLLIN)
        if pending.poll(0):
            raise OwnerStopped("owner disconnected")
        if self.target.identity() != self._identity:
            raise PermissionError("display replaced")

    def retain(self):
        # A late native worker must keep the abstract socket bound after the host exits.
        with self._lock:
            self.check()
            return self._address.dup()

    def _watch(self):
        while not self.stopped.wait(.02):
            try:
                self.check()
            except (OSError, ValueError) as error:
                self.revoke(error)
                return

    def bind(self, emit):
        with self._lock:
            self.check()
            if self._callback is not None:
                raise PermissionError("allocation already bound")
            self._callback = emit

    def revoke(self, error=None):
        with self._lock:
            if self.stopped.is_set():
                return
            if not isinstance(error, OwnerStopped):
                self.failure = error
            self.stopped.set()
            emit = self._callback
        if emit is not None:
            emit("revoke")

    def __exit__(self, *_):
        try:
            self.revoke()
            if self._watcher:
                self._watcher.join(timeout=1)
        finally:
            self._address.close()
            self._address = None


class Controls:
    """The surrounding allocator owns the lock until input and capture are drained."""

    def __init__(self, owner, emit):
        self.owner, self.emit = owner, emit

    def _forward(self, event):
        self.emit("video_failed" if self.owner.failure is not None else event)

    def start(self):
        self.owner.bind(self._forward)

    def stop(self):
        self.owner.revoke()

    def close(self):
        self.stop()
