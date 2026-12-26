"""Bound XCB connection and checked root geometry. No DISPLAY lookup or reconnection."""
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, Thread
import socket
import struct

from ...diagnostics import cleanup_step
from ...input.contract import TargetChanged


@dataclass(frozen=True, slots=True)
class Root:
    window: int
    visual: int
    depth: int
    width: int
    height: int

    @classmethod
    def inspect(cls, setup, target):
        if len(setup.roots) != 1:
            raise PermissionError("one X11 screen required")
        screen = setup.roots[0]
        if (screen.width_in_pixels, screen.height_in_pixels) != (target.width, target.height):
            raise TargetChanged("display size changed")
        visual = next((v for d in screen.allowed_depths for v in d.visuals
                       if v.visual_id == screen.root_visual), None)
        if (setup.image_byte_order != 0 or screen.root_depth not in (24, 32)
                or visual is None or visual._class != 4
                or (visual.red_mask, visual.green_mask, visual.blue_mask) != (0xff0000, 0xff00, 0xff)
                or not any(f.depth == screen.root_depth and f.bits_per_pixel == 32
                           and f.scanline_pad == 32 for f in setup.pixmap_formats)):
            raise ValueError("X11 root must use packed little-endian BGRX TrueColor")
        return cls(screen.root, screen.root_visual, screen.root_depth, target.width, target.height)

    @property
    def size(self):
        return self.width * self.height * 4

    def check(self, geometry):
        if ((geometry.root, geometry.depth, geometry.width, geometry.height)
                != (self.window, self.depth, self.width, self.height)):
            raise TargetChanged("root geometry changed")

    def validate(self, depth, visual, size):
        if (depth, visual, size) != (self.depth, self.visual, self.size):
            raise TargetChanged("unexpected image format or stride")


def defer_close(wait, close):
    """The owner has timed out. Only the last native user may release these resources."""
    def drain():
        wait()
        # There is no waiting caller to notify. Record a secondary cleanup failure.
        with cleanup_step(TimeoutError("deferred X11 shutdown"), "late X11 teardown"):
            close()

    Thread(target=drain, name="x11-drain", daemon=True).start()


class Link:
    """One dedicated socket per track. Pin the same server for capture and XTEST."""

    def __init__(self, owner):
        import xcffib
        from xcffib import shm, xproto, xtest  # register extensions before connecting
        owner.check()
        self.owner = owner
        self._lock = RLock()
        self._closed = False
        self._guard = owner.retain()
        self.connection = None
        try:
            self.connection = xcffib.connect(display=owner.target.display)
            self.core = self.connection.core
            with socket.fromfd(self.connection.get_file_descriptor(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                name = sock.getpeername()
                expected = "/tmp/.X11-unix/X" + owner.target.display[1:]
                if name not in (expected, b"\0" + expected.encode()):
                    raise PermissionError("unexpected X11 socket")
                self.server = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if self.server[1] not in (0, owner.target.identity()[2]):
                raise PermissionError("unexpected X11 server user")
            self.setup = self.connection.get_setup()
            self.root = Root.inspect(self.setup, owner.target)
            self.check()
        except BaseException as error:
            with cleanup_step(error, "X11 connection setup"):
                self.close()
            raise

    @contextmanager
    def io(self):
        # Never disconnect native XCB memory underneath a late device submission.
        with self._lock:
            if self._closed:
                raise PermissionError("display connection closed")
            yield self.core

    def check(self):
        self.owner.check()
        with self.io() as core:
            self.root.check(core.GetGeometry(self.root.window).reply())

    def extension(self, name):
        return self.core.QueryExtension(len(name), name).reply().present

    def interrupt(self):
        with socket.fromfd(self.connection.get_file_descriptor(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.shutdown(socket.SHUT_RDWR)

    def close(self):
        if not self._lock.acquire(blocking=False):
            timeout = TimeoutError("X11 submission did not exit")
            with cleanup_step(timeout, "X11 input interrupt"):
                self.interrupt()
            if not self._lock.acquire(timeout=1):
                defer_close(self._lock.acquire, self._finish_close)
                raise timeout
        self._finish_close()

    def _finish_close(self):
        try:
            if not self._closed:
                self._closed = True
                try:
                    if self.connection is not None:
                        self.connection.disconnect()
                finally:
                    self._guard.close()
        finally:
            self._lock.release()


class ScreenReader:
    def __init__(self, link, *, shared=True):
        self.link = link
        self._segment = None
        if shared and link.extension(b"MIT-SHM"):
            from .shm import Segment
            self._segment = Segment.create(link)

    @property
    def mode(self):
        return "shm" if self._segment else "get_image"

    def read(self):
        self.link.check()
        root = self.link.root
        if self._segment:
            pixels = self._segment.read(root)
        else:
            # xcffib's generated List would allocate a Python object slot per byte.
            # Consume the fixed GetImage reply header and the packed payload directly.
            req = self.link.core.GetImage(2, root.window, 0, 0, root.width, root.height, 0xffffffff)
            reply = self.link.connection.wait_for_reply(req.sequence)
            depth, words, visual = reply.unpack("=xB2xII20x")
            root.validate(depth, visual, 4 * words)
            pixels = bytes(reply.buf[32:32 + root.size])
        self.link.check()
        return pixels

    def close(self):
        if self._segment:
            self._segment.close()
