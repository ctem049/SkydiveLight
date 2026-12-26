"""Local decisions only. No text conversion, input history, coordinates or device I/O."""

from collections.abc import Callable
from time import perf_counter_ns


QUIET_NS = 1_000_000_000
CHECK_MS = 100

_CTRL = (0xA2, 0xA3)
_ALT = (0xA4, 0xA5)
# Do not count the generic aliases of left/right Shift, Ctrl and Alt twice.
_KEYS = tuple(k for k in range(8, 255) if k not in (0x10, 0x11, 0x12))
_FUNCTIONS = range(0x70, 0x88)
_PROTECTED = (*_CTRL, *_ALT, 0xA0, 0xA1, 0x5B, 0x5C, 0x5D, *_FUNCTIONS)
_BUTTONS = (1, 2, 4, 5, 6)
_F8, _F9, _F10 = 0x77, 0x78, 0x79
_HOTKEYS = (_F8, _F9, _F10)
_CTRL_MASK = sum(1 << key for key in _CTRL)
_ALT_MASK = sum(1 << key for key in _ALT)
_PROTECTED_MASK = sum(1 << key for key in _PROTECTED)
_HOT_MASK = sum(1 << key for key in _HOTKEYS)
_ORDINARY_FUNCTION_MASK = sum(1 << key for key in _FUNCTIONS if key not in _HOTKEYS)

# Win32 button-down and button-up messages. Wheel/position data is never used.
_BUTTON_CHANGE = {
    0x201: (1, True), 0x202: (1, False),  # left
    0x204: (2, True), 0x205: (2, False),  # right
    0x207: (4, True), 0x208: (4, False),  # middle
}


class Policy:
    """Owned by the hook thread. The only output is a local control kind."""

    def __init__(self, emit: Callable[[str], None], priority: bool,
                 now_ns: Callable[[], int] = perf_counter_ns):
        self._emit = emit
        self._priority = priority
        self._now = now_ns
        # Current physical holds only. Typematic repeats do not acquire extra holds.
        self._held = 0
        self._hot = 0
        self._quiet_after: int | None = None
        self._released_once = 0
        self._revision = 0
        self._next_check = 0
        self._away = False

    def prime(self, down: Callable[[int], bool]) -> None:
        """Only this initial snapshot tolerates a stale, unmodified ordinary key."""
        revision = self._revision
        keys = _KEYS if self._priority else (*_CTRL, *_ALT, *_HOTKEYS)
        pressed = sum(1 << key for key in keys if down(key))
        buttons = sum(1 << key for key in _BUTTONS if down(key)) if self._priority else 0
        if revision != self._revision:
            raise RuntimeError("Windows controls changed during initial snapshot")
        # Some devices leave a function key down across grants. An isolated
        # initial state gets only the normal quiet period. A new event (even a
        # repeat) takes ownership as usual. Never release a user's physical key.
        isolated_function = (not buttons and pressed.bit_count() == 1
                             and bool(pressed & _ORDINARY_FUNCTION_MASK))
        protect = pressed & _PROTECTED_MASK and not isolated_function
        self._held = buttons | (pressed if protect else 0)
        self._released_once = 0
        # An already held F9 or microphone shortcut is not fresh local consent.
        self._hot = pressed & _HOT_MASK
        if self._hot & (1 << _F10):
            self._emit("revoke")
            return
        if self._hot & (1 << _F8):
            self._emit("pause")
        if self._priority and (pressed or buttons):
            self._activity()

    def _mark(self, key: int, pressed: bool) -> None:
        self._released_once &= ~(1 << key)
        if pressed:
            self._held |= 1 << key
        else:
            self._held &= ~(1 << key)

    def _activity(self) -> None:
        entering = self._quiet_after is None
        self._quiet_after = self._now() + QUIET_NS
        if entering:
            self._emit("manual")

    def _reconcile(self, now: int, down: Callable[[int], bool], active: Callable[[], bool]) -> bool:
        """A zero key state can also mean the hook desktop is no longer accessible."""
        if now < self._next_check:
            return False
        self._next_check = now + CHECK_MS * 1_000_000
        revision = self._revision
        pending = self._held
        up = 0
        readable = active()
        if readable:
            while pending:
                bit = pending & -pending
                if not down(bit.bit_length() - 1):
                    up |= bit
                pending ^= bit
        if not readable or not active():
            self._released_once = 0
            self._away = True
            if self._priority:
                self._activity()
            return False
        if self._away:
            self._away = False
            if self._priority:
                self._activity()
        if revision != self._revision:
            self._released_once = 0
            return False
        released = up & self._released_once
        self._held &= ~released
        # A consumed hotkey may be absent from asynchronous state. Only a
        # physical key-up can re-arm F9 or another microphone toggle.
        self._released_once = up & ~released
        if released and self._priority:
            self._activity()
        return True

    def check(self, down: Callable[[int], bool] | None = None,
              active: Callable[[], bool] | None = None) -> None:
        now = self._now()
        if down is not None and (active is None or not self._reconcile(now, down, active)):
            return
        if not self._held and self._quiet_after is not None and now >= self._quiet_after:
            self._quiet_after = None
            self._emit("handoff")

    def keyboard(self, message: int, key: int, flags: int) -> bool:
        """Consume physical hotkeys only. Both normal and system keys can repeat."""
        if flags & 0x12 or not 0 <= key <= 255:  # injected or lower-IL injected
            return False
        if message not in (0x100, 0x101, 0x104, 0x105):
            return False
        self._revision += 1
        pressed = message in (0x100, 0x104)
        if key in _HOTKEYS:
            bit = 1 << key
            self._released_once &= ~bit
            if not pressed:
                self._hot &= ~bit
                self._held &= ~bit
                if self._quiet_after is not None:
                    self._activity()
            elif not self._hot & bit:
                self._hot |= bit
                if key == _F8:
                    audio = self._held & _CTRL_MASK and self._held & _ALT_MASK
                    self._emit("toggle_audio" if audio else "pause")
                else:
                    self._emit("resume" if key == _F9 else "revoke")
            return True
        if self._priority or key in _CTRL or key in _ALT:
            self._mark(key, pressed)
        if self._priority:
            self._activity()
        return False

    def mouse(self, message: int, flags: int, button: int = 0) -> bool:
        if not self._priority or flags & 0x03:  # injected or lower-IL injected
            return False
        self._revision += 1
        if message in _BUTTON_CHANGE:
            self._mark(*_BUTTON_CHANGE[message])
        elif message in (0x20B, 0x20C) and button in (1, 2):  # X buttons
            self._mark(4 + button, message == 0x20B)
        self._activity()
        return False
