"""Grant-local correlation of SendInput and injected low-level hook notifications."""

from collections import Counter, OrderedDict
from ctypes import c_size_t, sizeof
from secrets import randbits
from threading import Lock
from time import perf_counter_ns

from client.input.observations import InputObservation
from .packets import TAG


class Delivery:
    """No stored packets, key codes, coordinates or physical events. Never wait for a hook."""

    def __init__(self, observations, *, capacity=2048, clock=perf_counter_ns, refresh_keyboard=None):
        self._events = observations
        self._capacity = capacity
        self._clock = clock
        self._pending = OrderedDict()
        self._lock = Lock()
        self._refresh = refresh_keyboard
        self._missing = Counter()
        self._retry_at = 0

    def awaiting(self, action_id):
        with self._lock:
            return self._missing[action_id] > 0

    def finish(self, action_id):
        """Consume the evidence once. Late markers are useful only to diagnostics."""
        with self._lock:
            if not self._missing.pop(action_id, 0):
                return False
            now = self._clock()
            if now >= self._retry_at:
                self._refresh.set()
                self._retry_at = now + 2_000_000_000
            return True

    def _account(self, record):
        key = record[2].action_id
        if record[5] and self._missing[key]:
            self._missing[key] -= 1
            if not self._missing[key]:
                del self._missing[key]

    def submit(self, packets, action, category, operation, invoke):
        # The low-level hook can fire before SendInput returns. Do not hold the lock
        # across the syscall or feed hook results back into device control.
        if self._events is None and not any(p.kind for p in packets):
            return invoke()
        stamps = []
        with self._lock:
            for packet in packets:
                token = randbits(8 * sizeof(c_size_t))
                while token in (0, TAG) or token in self._pending:
                    token = randbits(8 * sizeof(c_size_t))
                if len(self._pending) >= self._capacity:
                    self._pending.popitem(last=False)
                lane = "keyboard" if packet.kind else "mouse"
                data = packet.key if packet.kind else packet.mouse
                data.extra = token
                watched = self._refresh is not None and lane == "keyboard" and operation != "cleanup"
                if watched:
                    self._missing[action.action_id] += 1
                self._pending[token] = (lane, self._clock(), action, category, operation, watched)
                stamps.append(token)
        sent = 0
        try:
            sent = invoke()
            return sent
        finally:
            if type(sent) is not int or not 0 <= sent <= len(stamps):
                sent = 0
            if sent < len(stamps):
                with self._lock:
                    for token in stamps[sent:]:
                        if record := self._pending.pop(token, None):
                            self._account(record)

    def observed(self, lane, token):
        when = self._clock()
        with self._lock:
            record = self._pending.get(token)
            if record is None or record[0] != lane:
                return
            del self._pending[token]
            self._account(record)
        _, started, action, category, operation, _ = record
        if self._events is not None and 0 <= when - started <= 2_000_000_000:
            self._events.post(InputObservation(action, "hook", category, operation,
                                               "observed", "", started, when))
