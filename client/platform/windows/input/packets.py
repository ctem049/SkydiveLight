"""Fixed-width Win32 INPUT ABI. No DLLs are touched by importing this module."""

import ctypes as C

from client.input.contract import Rect, Refusal, Refused


TAG = 0x46544852
KEY_UP, EXTENDED, UNICODE, SCANCODE = 2, 1, 4, 8
MOVE, ABSOLUTE, VIRTUAL_DESKTOP, NO_COALESCE = 1, 0x8000, 0x4000, 0x2000
BUTTONS = {1: (2, 4), 2: (32, 64), 3: (8, 16)}
WHEEL = {"up": (0x800, 120), "down": (0x800, -120),
         "left": (0x1000, -120), "right": (0x1000, 120)}
VK = {
    "BackSpace": 8, "Tab": 9, "Return": 13, "Escape": 27, "space": 32,
    "Page_Up": 33, "Page_Down": 34, "End": 35, "Home": 36, "Left": 37,
    "Up": 38, "Right": 39, "Down": 40, "Insert": 45, "Delete": 46,
    "KP_Enter": 13, "KP_Add": 107, "KP_Subtract": 109,
    "KP_Multiply": 106, "KP_Divide": 111,
    "Shift_L": 160, "Shift_R": 161, "Control_L": 162, "Control_R": 163,
    "Alt_L": 164, "Alt_R": 165,
    **{f"F{i}": 111 + i for i in (1, 2, 3, 4, 5, 6, 7, 11, 12)},
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
}
MOUSE_VK = {1: 1, 2: 4, 3: 2}
E0 = frozenset("Page_Up Page_Down End Home Left Up Right Down Insert Delete "
               "KP_Enter KP_Divide Control_R Alt_R".split())

NAVIGATION = {"Up": 0x48, "Down": 0x50, "Left": 0x4B, "Right": 0x4D, "space": 0x39}


class Keyboard(C.Structure):
    _fields_ = [("vk", C.c_uint16), ("scan", C.c_uint16), ("flags", C.c_uint32),
                ("time", C.c_uint32), ("extra", C.c_size_t)]


class Mouse(C.Structure):
    _fields_ = [("x", C.c_int32), ("y", C.c_int32), ("data", C.c_uint32),
                ("flags", C.c_uint32), ("time", C.c_uint32), ("extra", C.c_size_t)]


class Payload(C.Union):
    _fields_ = [("key", Keyboard), ("mouse", Mouse)]


class Input(C.Structure):
    _anonymous_ = ("payload",)
    _fields_ = [("kind", C.c_uint32), ("payload", Payload)]


def keyboard(vk, scan, flags):
    return Input(1, Payload(key=Keyboard(vk, scan, flags, 0, TAG)))


def mouse(flags, data=0, x=0, y=0):
    return Input(0, Payload(mouse=Mouse(x, y, data, flags, 0, TAG)))


def edge(key, mapped, mapping):
    """Return a matched down/up pair so a layout change cannot alter the release."""
    if isinstance(key, int):
        return tuple(mouse(flags) for flags in BUTTONS[key])
    vk = VK[key]
    flags = EXTENDED if key in E0 else 0
    scan = 0
    if mapping == "navigation":
        scan = NAVIGATION.get(key, 0)
    elif mapping in ("paired", "scan"):
        # Invalid, missing and multipart E1 mappings must not become unrelated scan keys.
        prefix, code = divmod(mapped, 256) if type(mapped) is int else (-1, 0)
        if prefix in (0, 0xE0) and 1 <= code <= 0x7F:
            scan = code
            if prefix == 0xE0 and key not in ("Return", "Shift_R", "space"):
                flags |= EXTENDED
        elif mapping == "paired":
            scan = NAVIGATION.get(key, 0)
    if mapping in ("scan", "navigation") and scan:
        flags |= SCANCODE
        vk = 0
    return keyboard(vk, scan, flags), keyboard(vk, scan, flags | KEY_UP)


def unicode_packets(char):
    encoded = char.encode("utf-16-le")
    for start in range(0, len(encoded), 2):
        unit = int.from_bytes(encoded[start:start+2], "little")
        yield keyboard(0, unit, UNICODE)
        yield keyboard(0, unit, UNICODE | KEY_UP)


def motion(x, y, bounds: Rect):
    left, top, right, bottom = bounds

    def normalized(value, origin, end):
        span = end - origin
        if not origin <= value < end or span > 65536:
            raise Refused(Refusal.POINT_SCOPE)
        return ((value - origin) * 65536 + 32768) // span

    return mouse(MOVE | ABSOLUTE | VIRTUAL_DESKTOP | NO_COALESCE,
                 x=normalized(x, left, right), y=normalized(y, top, bottom))
