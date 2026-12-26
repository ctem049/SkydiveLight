"""Translate canonical keys into tagged Quartz events on the device worker."""
import os
from time import monotonic, sleep

from client.input import Refused, Uncertain
from client.input.contract import Refusal, TargetChanged, _inside
from .bridge import focused_frame
from .geometry import unique_window, windows

CODES = dict(zip("asdfhgzxcvbqwerty1234659780ouiplnmjk",
                 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                  21, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 45, 46, 38, 40), strict=True))
CODES.update(Return=36, Tab=48, space=49, BackSpace=51, Escape=53, Command_R=54, Command_L=55,
             Shift_L=56, Alt_L=58, Control_L=59, Shift_R=60, Alt_R=61, Control_R=62,
             KP_Multiply=67, KP_Add=69, KP_Divide=75, KP_Enter=76, KP_Subtract=78,
             F1=122, F2=120, F3=99, F4=118, F5=96, F6=97, F7=98, F11=103, F12=111,
             Insert=114, Home=115, Page_Up=116, Delete=117, End=119, Page_Down=121,
             Left=123, Right=124, Down=125, Up=126)
# CoreGraphics event types and button numbers (protocol button 2 is middle).
BUTTONS = {1: (1, 2, 6, 0), 2: (25, 26, 27, 2), 3: (3, 4, 7, 1)}
FLAGS = {"Command": 1 << 20, "Control": 1 << 18, "Alt": 1 << 19, "Shift": 1 << 17}


def flags(held):
    result = 0
    for key in held:
        if isinstance(key, str):
            result |= FLAGS.get(key.partition("_")[0], 0)
    return result


class MacDevice:
    def __init__(self, target, marker, *, allow_paste=False):
        import Quartz
        self.q = Quartz
        self.target, self.marker = target, marker
        self.allow_paste = allow_paste
        self.held = set()
        self._key_pids = {}
        self.cleanup_failed = False
        self._permit = self._context = None
        self.destination = None
        self.last_click = None
        self.counts = {}

    def bind_submit(self, permit):
        if self._permit is not None or not callable(permit):
            raise ValueError("expected one input authority per device")
        self._permit = permit

    def _authorize(self):
        if self._permit is None or self._context is None:
            raise Refused(Refusal.NO_AUTHORITY)
        self._permit()
        monitors, kind, point, expected = self._context
        if kind in ("button", "scroll") and point != self.cursor():
            raise TargetChanged
        if self.check(monitors, kind, point) != expected:
            raise TargetChanged

    def cursor(self):
        point = self.q.CGEventGetLocation(self.q.CGEventCreate(None))
        return int(point.x), int(point.y)

    def _pointer(self, monitors, kind, point):
        # CGEventPost enqueues the move. A fast tap can still read the previous
        # position. Wait only for that move, before taking the window snapshot.
        explicit = point is not None
        if not explicit:
            point = self.cursor()
        if kind in ("button", "scroll") and self.destination:
            position, sent = self.destination
            # The initial cursor can be outside a shared window. Never send
            # there. Only a previously validated destination can be awaited.
            if monotonic() - sent < .25:
                if not any(_inside(r, position) for r in monitors):
                    raise Refused(Refusal.POINT_SCOPE)
                while any(abs(a - b) > 2 for a, b in zip(point, position)):
                    if explicit or monotonic() - sent >= .04:
                        raise TargetChanged
                    sleep(.0005)
                    point = self.cursor()
        if not any(_inside(r, point) for r in monitors):
            raise Refused(Refusal.POINT_SCOPE)
        return point

    def check(self, monitors, kind, point):
        from AppKit import NSWorkspace
        from objc import autorelease_pool
        self._context = None
        with autorelease_pool():
            if not self.q.CGPreflightPostEventAccess():
                raise Refused(Refusal.NO_AUTHORITY)
            keyboard = kind in ("key", "type")
            if not keyboard:
                point = self._pointer(monitors, kind, point)
            visible = tuple(windows())
            self.target.validate(visible=visible)
            if tuple(monitors) != tuple(m.native for m in sorted(self.target.maps, key=lambda m: m.source)):
                raise TargetChanged
            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            pid = app.processIdentifier() if app else None
            if keyboard and (not pid or pid == os.getpid()):
                raise TargetChanged
            if keyboard and self.target.requires_focus:
                if self.target.kind == "window" and pid != self.target.surfaces[0].pid:
                    raise TargetChanged
                # WindowServer stacking order can put a floating tool window
                # above the actual focused document on a different display.
                top = unique_window(visible, pid, focused_frame(pid))
                if top is None:
                    raise TargetChanged
                if self.target.kind == "display":
                    (left, upper, right, bottom), = monitors
                    x, y, r, b = top.bounds
                    if not (left <= x and upper <= y and r <= right and b <= bottom):
                        raise TargetChanged
            else:
                top = next((w for w in visible if (w.pid == pid if keyboard else _inside(w.bounds, point))), None)
            if top and top.pid == os.getpid():
                raise Refused(Refusal.FOCUS_SCOPE)
            if self.target.kind == "window":
                selected, = self.target.surfaces
                if pid != selected.pid or top != selected:
                    raise TargetChanged
            # A timed sequence can type, then move to a button. The runner
            # compares the two focus tokens. Only return the keyboard window's
            # identity when that same window is actually under the pointer.
            focus = pid, top.identifier if top else None
            if not keyboard and self.target.kind == "display" and top and top.pid != pid:
                focus = pid, None
            self._context = monitors, kind, point, focus
            return focus

    def _post(self, event, modifiers=None, *, release=False, recipient=None):
        q = self.q
        if event is None:
            raise Refused(Refusal.OS_REJECTED)
        if not release:
            self._authorize()
        q.CGEventSetFlags(event, flags(self.held) if modifiers is None else modifiers)
        q.CGEventSetIntegerValueField(event, q.kCGEventSourceUserData, self.marker)
        kind = q.CGEventGetType(event)
        if self.target.requires_focus and kind in (q.kCGEventKeyDown, q.kCGEventKeyUp, q.kCGEventFlagsChanged):
            # Keep the matching release with the verified process, even if a
            # focus change or revocation has already cleared the check context.
            if not release:
                recipient = self._context[3][0]
                self._permit()
            if not recipient:
                raise TargetChanged
            q.CGEventPostToPid(recipient, event)
            return recipient
        else:
            # Only the WindowServer can hit-test and route mouse and wheel
            # events. A PID-only mouse post can arrive with windowNumber 0.
            if self.target.kind == "window" and not release:
                from AppKit import NSWindow
                p = q.CGEventGetLocation(event)
                height = q.CGDisplayBounds(q.CGMainDisplayID()).size.height
                hit = NSWindow.windowNumberAtPoint_belowWindowWithWindowNumber_((p.x, height-p.y), 0)
                if hit != self.target.surfaces[0].identifier:
                    raise TargetChanged
            if not release:
                self._permit()
            q.CGEventPost(q.kCGHIDEventTap, event)

    def _edge(self, key, down):
        q = self.q
        if down == (key in self.held):
            raise Refused(Refusal.ALREADY_OWNED if down else Refusal.NOT_OWNED)
        after = self.held | {key} if down else self.held - {key}
        if isinstance(key, str):
            code = CODES.get(key.lower() if len(key) == 1 else key)
            if code is None:
                raise Refused(Refusal.UNMAPPED_KEY)
            # Do not let model actions trigger the alternative emergency shortcut.
            if ("s" in after or "S" in after) and flags(after) & 0xC0000 == 0xC0000 and down:
                raise Refused(Refusal.SHORTCUT_CONFLICT)
            event = q.CGEventCreateKeyboardEvent(None, code, down)
        else:
            pos = self.cursor()
            kinds = BUTTONS[key]
            event = q.CGEventCreateMouseEvent(None, kinds[0 if down else 1], pos, kinds[3])
            if down:
                now = monotonic()
                previous = self.last_click
                self.counts[key] = 2 if previous and previous[:2] == (key, pos) and now-previous[2] < .4 else 1
                self.last_click = (key, pos, now) if self.counts[key] == 1 else None
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, self.counts[key])
        recipient = self._post(event, flags(after), release=not down, recipient=self._key_pids.get(key))
        if down and recipient is not None:
            self._key_pids[key] = recipient
        elif not down:
            self._key_pids.pop(key, None)
        self.held = after

    def down(self, key):
        self._edge(key, True)

    def up(self, key):
        self._edge(key, False)

    def cleanup_up(self, key):
        # A known press must be released even after the worker's permit expires.
        if key not in self.held:
            raise Refused(Refusal.NOT_OWNED)
        try:
            self.up(key)
        except Exception:
            self.cleanup_failed = True
            raise

    def _pair(self, press, release, modifiers):
        # Build both events before posting either. The only permitted cleanup
        # is the matching release after a successful first edge.
        if press is None or release is None:
            raise Refused(Refusal.OS_REJECTED)
        recipient = self._post(press, modifiers)
        try:
            self._post(release, 0, release=True, recipient=recipient)
        except Exception as exc:
            self.cleanup_failed = True
            raise Uncertain from exc

    def move(self, x, y):
        button = next((k for k in BUTTONS if k in self.held), None)
        kind, number = BUTTONS[button][2:] if button else (5, 0)
        if button:
            self.last_click = None
        self._post(self.q.CGEventCreateMouseEvent(None, kind, (x, y), number))
        self.destination = (x, y), monotonic()

    def scroll(self, direction):
        v, h = {"up": (1, 0), "down": (-1, 0), "left": (0, 1), "right": (0, -1)}[direction]
        q = self.q
        point = self.cursor()
        source = q.CGEventSourceCreate(q.kCGEventSourceStateHIDSystemState)
        q.CGEventSourceSetUserData(source, self.marker)
        # A phase-less synthetic wheel can reach the session tap without ever
        # reaching AppKit. Close each gesture without applying a second delta.
        events = []
        for phase, dy, dx in ((q.kCGScrollPhaseBegan, v, h), (q.kCGScrollPhaseEnded, 0, 0)):
            event = q.CGEventCreateScrollWheelEvent(source, q.kCGScrollEventUnitLine, 2, dy, dx)
            if event is None:
                raise Refused(Refusal.OS_REJECTED)
            q.CGEventSetLocation(event, point)
            q.CGEventSetIntegerValueField(event, q.kCGScrollWheelEventScrollPhase, phase)
            events.append(event)
        self._pair(*events, flags(self.held))

    def text(self, char):
        events = [self.q.CGEventCreateKeyboardEvent(None, 0, down) for down in (True, False)]
        for e in events:
            if e is None:
                raise Refused(Refusal.OS_REJECTED)
            self.q.CGEventKeyboardSetUnicodeString(e, len(char.encode("utf-16-le")) // 2, char)
        self._pair(*events, 0)

    def paste(self, text, guard):
        if not self.allow_paste:
            return False
        from AppKit import NSPasteboard, NSPasteboardTypeString
        from objc import autorelease_pool
        with autorelease_pool():
            guard()
            self._authorize()
            board = NSPasteboard.generalPasteboard()
            # Never flatten rich data, file URLs, or multiple items into a string.
            before = board.changeCount()
            if len(board.pasteboardItems() or []) > 1 or set(board.types() or []) - {NSPasteboardTypeString}:
                return False
            old = board.stringForType_(NSPasteboardTypeString)
            press = self.q.CGEventCreateKeyboardEvent(None, CODES["v"], True)
            release = self.q.CGEventCreateKeyboardEvent(None, CODES["v"], False)
            if press is None or release is None:
                return False
            guard()
            if board.changeCount() != before:
                return False
            self._permit()
            written = board.clearContents()
            try:
                self._permit()
                if not board.setString_forType_(text, NSPasteboardTypeString):
                    return False
                written = board.changeCount()
                guard()
                if board.changeCount() != written:
                    raise Refused(Refusal.CLIPBOARD_CHANGED)
                self._pair(press, release, FLAGS["Command"])
                sleep(.1)
                return True
            finally:
                if board.changeCount() == written:
                    board.clearContents()
                    if old is not None:
                        board.setString_forType_(old, NSPasteboardTypeString)
