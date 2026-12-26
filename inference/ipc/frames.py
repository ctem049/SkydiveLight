"""Per-session single-writer RGB slots. The socket publishes ownership and order."""
from dataclasses import dataclass
from errno import ENOSPC
import mmap
import os
from pathlib import Path
import re
from secrets import token_hex
import stat
from struct import Struct
import sys

from ..api import RGB


_HEADER = Struct("<QQ")  # publication number and source frame sequence
_KEY = re.compile("[a-f0-9]{64}")


def local_directory():
    """Never accept a filesystem path supplied by a remote party."""
    if os.name == "nt":
        return None  # Windows has session-local anonymous named mappings.
    if sys.platform == "darwin":
        from tempfile import gettempdir
        # Darwin has no /dev/shm. Both local peers open the same private file.
        # The client unlinks it after the challenge and before publishing pixels.
        root = Path(gettempdir())
    else:
        root = Path("/dev/shm")
    directory = root / f"skydivelight-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink():
        raise OSError("invalid shared memory directory")
    return directory


def _reserve(fd, size):
    if hasattr(os, "posix_fallocate"):
        os.posix_fallocate(fd, 0, size)
    elif sys.platform == "darwin":
        import fcntl
        # Darwin <sys/fcntl.h>, fstore_t. F_ALLOCATEALL also permits fragmented
        # extents. F_PREALLOCATE alone does not advance the logical file size.
        preallocate, allocate_all, physical_eof = 42, 4, 3
        store = Struct("=Iiqqq")
        request = store.pack(allocate_all, physical_eof, 0, size, 0)
        result = fcntl.fcntl(fd, preallocate, request)
        if store.unpack(result)[-1] < size:
            raise OSError(ENOSPC, "incomplete frame allocation")
        os.ftruncate(fd, size)
    else:
        raise OSError("space reservation unavailable")


@dataclass(frozen=True, slots=True)
class Grid:
    width: int
    height: int
    count: int = 8

    def __post_init__(self):
        if (not all(type(n) is int and 128 <= n <= 8192 and n % 32 == 0
                    for n in (self.width, self.height))
                or not 65536 <= self.width * self.height <= RGB.MAX_PIXELS
                or type(self.count) is not int or not 1 <= self.count <= 8):
            raise ValueError("invalid slot layout")

    @property
    def stride(self):
        return _HEADER.size + 3 * self.width * self.height


class Frames:
    """No views escape consume(). The writer cannot reuse a slot until the copy finishes."""

    def __init__(self, grid, key, directory, *, owner):
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError("invalid slot key")
        self.grid, self.key, self.owner = grid, key, owner
        self.serial = 0
        self.path = None
        size = grid.count * grid.stride
        if os.name == "nt":
            # Named transient mappings for the isolated Windows loopback transport.
            self.buffer = mmap.mmap(-1, size, tagname="Local\\skydivelight-" + key)
        else:
            self.buffer = self._map(Path(directory), size)

    @classmethod
    def create(cls, grid, directory):
        return cls(grid, token_hex(32), directory, owner=True)

    def _map(self, directory, size):
        if sys.platform != "darwin" and not hasattr(os, "posix_fallocate"):
            raise OSError("space reservation unavailable")
        parent = directory.stat()
        if (not directory.is_absolute() or parent.st_uid != os.getuid()
                or parent.st_mode & 0o077 or not stat.S_ISDIR(parent.st_mode)):
            raise PermissionError("shared frames require a private directory")
        path = directory / ("frames-" + self.key)
        flags = os.O_RDWR | os.O_NOFOLLOW
        if self.owner:
            flags |= os.O_CREAT | os.O_EXCL
        fd = os.open(path, flags, 0o600)
        try:
            if self.owner:
                self.path = path
                # Reserve the entire span before use. Sparse files can fault on a full volume.
                _reserve(fd, size)
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077 or info.st_size != size or info.st_nlink != 1):
                raise ValueError("invalid private frame mapping")
            return mmap.mmap(fd, size)
        except BaseException:
            self.unlink()
            raise
        finally:
            os.close(fd)

    def unlink(self):
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None

    def close(self):
        self.unlink()
        self.buffer.close()

    def challenge(self, nonce=None):
        """Prove shared access over authenticated TLS before sending any pixels."""
        at = _HEADER.size
        if nonce is not None:
            self.buffer[at:at + 32] = nonce
        return self.buffer[at:at + 32].hex()

    def publish(self, image):
        if not self.owner:
            raise ValueError("read-only slot endpoint")
        g = self.grid
        if (image.width, image.height) != (g.width, g.height) or image.seq >= 2**64:
            return None
        for slot in range(g.count):
            at = slot * g.stride
            if _HEADER.unpack_from(self.buffer, at)[0] == 0:
                self.buffer[at + _HEADER.size:at + g.stride] = image.pixels
                self.serial += 1
                _HEADER.pack_into(self.buffer, at, self.serial, image.seq)
                return slot, self.serial
        return None

    def consume(self, seq, width, height, slot, serial):
        g = self.grid
        if (self.owner or type(slot) is not int or not 0 <= slot < g.count
                or type(serial) is not int or serial != self.serial + 1
                or type(seq) is not int or (width, height) != (g.width, g.height)):
            raise ValueError("invalid frame reference")
        at = slot * g.stride
        if _HEADER.unpack_from(self.buffer, at) != (serial, seq):
            raise ValueError("stale frame reference")
        pixels = self.buffer[at + _HEADER.size:at + g.stride]
        _HEADER.pack_into(self.buffer, at, 0, 0)
        self.serial = serial
        return pixels
