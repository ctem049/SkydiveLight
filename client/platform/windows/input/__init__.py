"""Native authorized Windows desktop, monitor or foreground window input."""

from time import perf_counter, sleep

from client.input import Refused, Uncertain
from shared.actions.keys import MODIFIERS
from client.input.contract import Interrupted, Refusal, TargetChanged, rect
from client.input.observations import key_category, metadata
from .delivery import Delivery
from .native import Native
from .. import DEFAULT_MAPPING, KEY_MAPPINGS, PASTE_READ_MS
from .packets import (MOVE, NO_COALESCE, KEY_UP, MOUSE_VK, TAG, VK, WHEEL, edge, keyboard,
                      motion, mouse, unicode_packets)


def _contains(bounds, point):
    l, t, r, b = bounds
    x, y = point
    return l <= x < r and t <= y < b


def _within(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


class WindowsDevice:
    """One instance per grant. Construction never calls SendInput."""

    def __init__(self, *, hwnd=None, monitor=None, mapping=DEFAULT_MAPPING, paste_read_ms=PASTE_READ_MS,
                 api=None, refresh_keyboard=None):
        if type(paste_read_ms) is not int or not 1 <= paste_read_ms <= 1000:
            raise ValueError("invalid paste read interval")
        self.paste_read_ms = paste_read_ms
        if hwnd is not None and (type(hwnd) is not int or hwnd <= 0 or monitor is not None):
            raise ValueError("choose one valid window or monitor")
        if mapping not in KEY_MAPPINGS:
            raise ValueError("unsupported key mapping")
        self.monitor = rect(monitor) if monitor is not None else None
        self.mapping = mapping
        self.hwnd = hwnd
        self.api = api if api is not None else Native()
        self.owner = None if hwnd is None else self.api.owner(hwnd)
        self._releases = {}
        self._sources = {}
        self._observe = self._current = self._delivery = None
        self._refresh_keyboard = refresh_keyboard
        self.cleanup_failed = False
        self._bounds = self._focus = None
        self._permit = self._context = None

    def bind_observe(self, observe, current):
        self._observe, self._current = observe, current
        if observe is None and self._refresh_keyboard is None:
            return None
        self._delivery = Delivery(observe, refresh_keyboard=self._refresh_keyboard)
        return self._delivery if self._refresh_keyboard is not None else None

    def observe_injected(self, lane, token):
        if self._delivery is not None:
            self._delivery.observed(lane, token)

    def _source(self):
        action = self._current() if self._current else None
        return metadata(action) if action is not None else None

    def bind_submit(self, permit):
        """Attach the worker's current-job authority, independent of the event loop."""
        self._permit = permit

    def authorize(self):
        if self._permit is None:
            raise Refused(Refusal.NO_AUTHORITY)
        self._permit()
        if self._context is not None:
            monitors, kind, point, expected = self._context
            if self.check(monitors, kind, point) != expected:
                raise TargetChanged
        # Last check after any potentially slow OS or geometry queries.
        self._permit()

    def cursor(self):
        return self.api.cursor()

    def check(self, monitors, kind, point=None):
        api = self.api
        screens = api.screens()
        self._bounds = (min(r[0] for r in screens), min(r[1] for r in screens),
                        max(r[2] for r in screens), max(r[3] for r in screens))
        foreground, tid, pid, focus, capture = api.focus()
        if (self.hwnd is not None or self.monitor is not None) and kind in ("key", "type"):
            if not focus or api.top(focus) != foreground:
                raise Refused(Refusal.FOCUS_SCOPE)
        if self.hwnd is not None:
            if (self.hwnd != foreground or self.owner != (tid, pid) or len(monitors) != 1
                    or monitors[0] not in api.bounds(self.hwnd)
                    or focus and api.top(focus) != self.hwnd
                    or capture and api.top(capture) != self.hwnd):
                raise Refused(Refusal.WINDOW_SCOPE)
        elif self.monitor is not None:
            if self.monitor not in screens or monitors != (self.monitor,):
                raise Refused(Refusal.LAYOUT_CHANGED)
            if kind in ("key", "type", "scroll") and not any(
                    _within(self.monitor, r) for r in api.bounds(foreground)):
                raise Refused(Refusal.WINDOW_SCOPE)
            if capture and not any(_within(self.monitor, r) for r in api.bounds(capture)):
                raise Refused(Refusal.CAPTURE_SCOPE)
        elif screens != monitors:
            raise Refused(Refusal.LAYOUT_CHANGED)

        if kind in ("move", "button", "scroll"):
            pos = api.cursor() if point is None else point
            if (not any(_contains(r, pos) for r in monitors)
                    or not any(_contains(r, pos) for r in screens)):
                raise Refused(Refusal.POINT_SCOPE)
            if self.hwnd is not None:
                target = api.hit(pos)
                if not target or api.top(target) != self.hwnd:
                    raise Refused(Refusal.HIT_SCOPE)
        # Never clear modifiers held by the user. Refuse ambiguous combinations.
        for key in MODIFIERS:
            if key not in self._releases and api.busy(VK[key]):
                raise Refused(Refusal.MODIFIER_BUSY)
        if api.busy(91) or api.busy(92):
            raise Refused(Refusal.SYSTEM_BUSY)
        self._focus = focus
        identity = foreground, tid, pid, focus
        self._context = monitors, kind, point, identity
        return identity

    def _submit(self, packets, permit, category, operation, *, source=None, focus=None):
        def invoke(allowed):
            if focus is not None:
                return self.api.paste_message(focus, permit=allowed)
            return self._delivery.submit(packets, origin, category, operation,
                                         lambda: self.api.send(*packets, permit=allowed))

        origin = source or self._source()
        if self._delivery is None or origin is None:
            if focus is not None:
                return self.api.paste_message(focus, permit=permit)
            return self.api.send(*packets, permit=permit)
        if self._observe is None:
            return invoke(permit)
        count = 1 if focus is not None else len(packets)
        return self._observe.submit(origin, category, operation, count, invoke, permit)

    def paste_message(self, focus, permit):
        self._submit((), permit, "paste", "paste_message", focus=focus)

    def _send(self, packet, category, operation):
        sent = self._submit((packet,), self.authorize, category, operation)
        if type(sent) is not int or sent not in (0, 1):
            raise Uncertain
        if not sent:
            raise Refused(Refusal.OS_REJECTED)

    def _submit_edges(self, packets, permit, category, operation, *, owned):
        """Only confirmed prefixes can be repaired. Never retry an uncertain batch."""
        try:
            sent = self._submit(packets, permit, category, operation)
        except (Refused, Interrupted):
            raise
        except Uncertain:
            # Long-lived physical holds need a verified release ledger. Text
            # strokes and paste already report uncertain delivery independently.
            if owned:
                self.cleanup_failed = True
            raise
        except Exception:
            self.cleanup_failed = True
            raise Uncertain from None
        if type(sent) is not int or not 0 <= sent <= len(packets):
            self.cleanup_failed = True
            raise Uncertain
        if not sent:
            raise Refused(Refusal.OS_REJECTED)
        return sent

    def strokes(self, *packets, ready=None):
        """One Unicode scalar or paste chord. Repair only a confirmed partial prefix."""
        def permit():
            if ready is not None:
                ready()
            self.authorize()

        category, operation = ("paste", "paste_shortcut") if ready else ("text", "unicode")
        sent = self._submit_edges(packets, permit, category, operation, owned=False)
        if sent == len(packets):
            return
        # Down/up packets are nested for Ctrl+V, sequential for surrogate pairs.
        owned = []
        for packet in packets[:sent]:
            k = packet.key
            if k.flags & KEY_UP:
                owned.pop()
            else:
                owned.append(keyboard(k.vk, k.scan, k.flags | KEY_UP))
        if owned:
            def permit_cleanup():
                if not owned or any(not (p.key.flags & KEY_UP) for p in owned):
                    raise Refused(Refusal.NOT_OWNED)

            try:
                count = self._submit(tuple(reversed(owned)), permit_cleanup, category, "cleanup")
                if type(count) is not int or count != len(owned):
                    self.cleanup_failed = True
            except Exception:
                self.cleanup_failed = True
        raise Uncertain

    def _available(self, keys):
        for key in keys:
            vk = MOUSE_VK[key] if type(key) is int else VK[key]
            if key in self._releases:
                raise Refused(Refusal.ALREADY_OWNED)
            if self.api.busy(vk):
                raise Refused(Refusal.BUTTON_BUSY if type(key) is int else Refusal.KEY_BUSY)

    def _pair(self, key):
        scan = self.mapping in ("paired", "scan") and isinstance(key, str)
        return edge(key, self.api.scan(VK[key]) if scan else 0, self.mapping)

    def _press(self, keys, pairs, category, operation, *, tap=False):
        packets = pairs[0] if tap else tuple(down for down, _ in pairs)

        def permit():
            self._available(keys)
            self.authorize()

        sent = self._submit_edges(packets, permit, category, operation, owned=True)
        if tap and sent == len(packets):
            return
        # Only accepted downs become owned. A partial click owns just its button.
        for key, (_, up) in zip(keys[:sent], pairs):
            self._releases[key] = up
            if self._observe:
                self._sources[key] = self._source()
        if sent < len(packets):
            for key in reversed(keys[:sent]):
                try:
                    self.cleanup_up(key)
                except Exception:
                    self.cleanup_failed = True
            raise Uncertain

    def down(self, key):
        self._available((key,))
        self._press((key,), (self._pair(key),), key_category(key),
                    "mouse_down" if type(key) is int else "key_down")

    def press_chord(self, keys):
        """Submit the chord downs together. The worker still times and releases the tap."""
        self._available(keys)
        self._press(keys, tuple(self._pair(key) for key in keys), "chord", "key_down")

    def click(self, button):
        self._available((button,))
        self._press((button,), (self._pair(button),), "button", "mouse_click", tap=True)

    def cleanup_up(self, key):
        self.up(key, cleanup=True)

    def up(self, key, *, cleanup=False):
        if key not in self._releases:
            raise Refused(Refusal.NOT_OWNED)
        packet = self._releases[key]

        def permit_release():
            # A known release remains necessary even after the grant has ended.
            if self._releases.get(key) is not packet:
                raise Refused(Refusal.NOT_OWNED)

        operation = "cleanup" if cleanup else ("mouse_up" if type(key) is int else "key_up")
        source = self._sources.get(key) if cleanup else None
        sent = self._submit((packet,), permit_release, key_category(key), operation, source=source)
        if type(sent) is not int or sent not in (0, 1):
            raise Uncertain
        if not sent:
            raise Refused(Refusal.OS_REJECTED)
        del self._releases[key]
        self._sources.pop(key, None)

    def move_relative(self, dx, dy):
        """Relative counts for cursor-locked games. Never extend a scoped grant."""
        if self.hwnd is not None or self.monitor is not None:
            return False
        self._send(mouse(MOVE | NO_COALESCE, x=dx, y=dy), "move", "mouse_relative")
        return True

    def move(self, x, y):
        self._send(motion(x, y, self._bounds), "move", "mouse_move")
        # SendInput queues events in order. A synchronous cursor read may still
        # see the previous position. Keep the stricter check for scoped grants.
        if self.hwnd is not None or self.monitor is not None:
            # No replay. Sample only the queued move, never permit a subsequent
            # scoped click until position and authority have both been checked.
            deadline = perf_counter() + .008
            while self.api.cursor() != (x, y):
                if perf_counter() >= deadline:
                    raise Uncertain
                self.authorize()
                sleep(.001)
            self.authorize()

    def scroll(self, direction):
        self._send(mouse(*WHEEL[direction]), "scroll", "wheel")

    def text(self, char):
        self.strokes(*unicode_packets(char))

    def paste(self, text, guard):
        if not self._focus or self._releases:
            return False
        from .paste import paste
        return paste(self, text, guard, self._focus)


__all__ = ("WindowsDevice", "TAG")
