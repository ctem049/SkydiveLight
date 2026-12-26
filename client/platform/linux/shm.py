"""Optional Linux MIT-SHM fast path. Only the attached client and X server own it."""
from ctypes import CDLL, c_int, c_size_t, c_void_p, string_at


class Segment:
    @classmethod
    def create(cls, link):
        import xcffib
        from xcffib import shm
        api = CDLL(None, use_errno=True)
        api.shmget.argtypes = (c_int, c_size_t, c_int)
        api.shmat.argtypes = (c_int, c_void_p, c_int)
        api.shmat.restype = c_void_p
        api.shmdt.argtypes = (c_void_p,)
        api.shmctl.argtypes = (c_int, c_int, c_void_p)
        ident = api.shmget(0, link.root.size, 0o600)  # IPC_PRIVATE
        if ident < 0:
            return None
        try:
            pointer = api.shmat(ident, None, 0)
            if pointer == c_void_p(-1).value:
                return None
            try:
                extension = link.connection(shm.key)
                handle = link.connection.generate_id()
                extension.AttachChecked(handle, ident, False).check()
            except Exception as error:
                api.shmdt(pointer)
                if isinstance(error, xcffib.Error):
                    return None
                raise
            return cls(api, pointer, extension, handle)
        finally:
            # Mark for removal immediately, even when the server rejects the attachment.
            api.shmctl(ident, 0, None)

    def __init__(self, api, pointer, extension, handle):
        self.api, self.pointer = api, pointer
        self.extension, self.handle = extension, handle

    def read(self, root):
        image = self.extension.GetImage(root.window, 0, 0, root.width, root.height,
                                        0xffffffff, 2, self.handle, 0).reply()
        root.validate(image.depth, image.visual, image.size)
        return string_at(self.pointer, image.size)

    def close(self):
        if self.pointer:
            try:
                self.extension.DetachChecked(self.handle).check()
            finally:
                self.api.shmdt(self.pointer)
                self.pointer = None
