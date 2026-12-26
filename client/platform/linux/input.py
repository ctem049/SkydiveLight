"""XTEST device. Scheduling, command syntax and receipts belong to the common executor."""
from shared.actions.keys import PUNCTUATION
from ...input.contract import Interrupted, Refusal, Refused, TargetChanged, Uncertain

# X11 keysyms, not layout-specific hardware keycodes.
_SPECIAL = {
    "BackSpace": 0xff08, "Tab": 0xff09, "Return": 0xff0d, "Escape": 0xff1b, "space": 32,
    "Home": 0xff50, "Left": 0xff51, "Up": 0xff52, "Right": 0xff53, "Down": 0xff54,
    "Page_Up": 0xff55, "Page_Down": 0xff56, "End": 0xff57, "Insert": 0xff63, "Delete": 0xffff,
    "Shift_L": 0xffe1, "Shift_R": 0xffe2, "Control_L": 0xffe3, "Control_R": 0xffe4,
    "Alt_L": 0xffe9, "Alt_R": 0xffea, "KP_Enter": 0xff8d, "KP_Multiply": 0xffaa,
    "KP_Add": 0xffab, "KP_Subtract": 0xffad, "KP_Divide": 0xffaf,
    **{f"F{i}": 0xffbd + i for i in (1, 2, 3, 4, 5, 6, 7, 11, 12)},
    **{name: ord(char) for char, name in PUNCTUATION.items()},
}
_WHEEL = {"up": 4, "down": 5, "left": 6, "right": 7}


def keymap(first, mapping):
    result = {}
    width = mapping.keysyms_per_keycode
    if not width:
        raise RuntimeError("empty X11 keymap")
    for offset in range(0, len(mapping.keysyms), width):
        for level in range(min(width, 2)):
            symbol = mapping.keysyms[offset + level]
            if symbol and (symbol not in result or result[symbol][1] > level):
                result[symbol] = (first + offset // width, level)
    return result


class XTest:
    def __init__(self, link):
        from xcffib import xtest
        if not link.extension(b"XTEST"):
            raise PermissionError("XTEST not available on this display")
        self.link = link
        self.extension = link.connection(xtest.key)
        self.extension.GetVersion(2, 2).reply()
        first = link.setup.min_keycode
        self.mapping = keymap(first, link.core.GetKeyboardMapping(
            first, link.setup.max_keycode - first + 1).reply())

    def focus(self):
        with self.link.io() as core:
            return core.GetInputFocus().reply().focus

    def pointer(self):
        with self.link.io() as core:
            point = core.QueryPointer(self.link.root.window).reply()
        if not point.same_screen or point.root != self.link.root.window:
            raise Refused(Refusal.CURSOR_QUERY)
        return point

    def check_free(self, button, code, symbol):
        if button:
            if code < 6 and self.pointer().mask & (1 << (7 + code)):
                raise Refused(Refusal.BUTTON_BUSY)
        else:
            with self.link.io() as core:
                mapping = core.GetKeyboardMapping(code, 1).reply()
                if keymap(code, mapping).get(symbol) != self.mapping.get(symbol):
                    raise Refused(Refusal.LAYOUT_CHANGED)
                state = core.QueryKeymap().reply()
            if state.keys[code // 8] & (1 << (code % 8)):
                raise Refused(Refusal.KEY_BUSY)

    def send(self, event, code, x=0, y=0):
        try:
            with self.link.io():
                self.extension.FakeInputChecked(event, code, 0, self.link.root.window, x, y, 0).check()
        except Exception as error:
            raise Uncertain from error


class Device:
    def __init__(self, api):
        self.api = api
        self.cleanup_failed = False
        self._owned = {}
        self._permit = self._focus = None

    def bind_submit(self, permit):
        self._permit = permit

    def check(self, monitors, kind, point=None):
        link = self.api.link
        if monitors != (link.owner.target.rect,):
            raise Refused(Refusal.LAYOUT_CHANGED)
        self._live()
        if point is not None:
            self._inside(*point)
        self._focus = None
        if kind in ("type", "key"):
            self._focus = self.api.focus()
            # None and PointerRoot do not identify a focused application.
            if self._focus in (0, 1, link.root.window):
                raise Refused(Refusal.NO_FOREGROUND)
        return self._focus

    def _inside(self, x, y):
        root = self.api.link.root
        if not (0 <= x < root.width and 0 <= y < root.height):
            raise Refused(Refusal.POINT_SCOPE)

    def cursor(self):
        p = self.api.pointer()
        self._inside(p.root_x, p.root_y)
        return p.root_x, p.root_y

    def _live(self):
        try:
            self.api.link.check()
        except PermissionError:
            raise Interrupted from None

    def _authorize(self):
        if not self._permit:
            raise Refused(Refusal.NO_AUTHORITY)
        self._live()
        if self._focus is not None and self.api.focus() != self._focus:
            raise TargetChanged
        self._permit()

    def _map(self, symbol):
        if symbol not in self.api.mapping:
            raise Refused(Refusal.LAYOUT_CHANGED)
        return self.api.mapping[symbol]

    def _down(self, key, code, symbol=None):
        button = type(key) is int
        if key in self._owned or (button, code) in self._owned.values():
            raise Refused(Refusal.ALREADY_OWNED)
        self.api.check_free(button, code, symbol)
        self._authorize()
        self.api.send(4 if button else 2, code)
        self._owned[key] = button, code

    def down(self, key):
        if type(key) is int:
            self._down(key, key)
        else:
            symbol = ord(key.lower()) if len(key) == 1 else _SPECIAL.get(key)
            code, _ = self._map(symbol)
            self._down(key, code, symbol)

    def up(self, key):
        self._authorize()
        self.cleanup_up(key)

    def cleanup_up(self, key):
        if key not in self._owned:
            raise Refused(Refusal.NOT_OWNED)
        # Cleanup uses only the original connection and physical code. No rebind or replay.
        button, code = self._owned.pop(key)
        try:
            self.api.send(5 if button else 3, code)
        except Exception:
            self.cleanup_failed = True
            raise

    def move(self, x, y):
        self._inside(x, y)
        self._authorize()
        self.api.send(6, 0, x, y)

    def scroll(self, direction):
        code = _WHEEL[direction]
        self._down(code, code)
        self.cleanup_up(code)

    def text(self, char):
        symbol = {"\t": 0xff09, "\r": 0xff0d, "\n": 0xff0d}.get(char, ord(char))
        if symbol > 255:
            symbol |= 0x01000000
        code, shifted = self._map(symbol)
        if self.api.pointer().mask & 0xff & ~0x10:  # NumLock is harmless for ordinary text.
            raise Refused(Refusal.MODIFIER_BUSY)
        if shifted:
            self.down("Shift_L")
        try:
            self._down(char, code, symbol)
            self.cleanup_up(char)
        finally:
            if shifted:
                self.cleanup_up("Shift_L")
