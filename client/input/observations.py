"""Payload-free assistant input facts, delivered to the caller's event loop."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import BoundedSemaphore
from time import perf_counter_ns
from typing import Literal

from shared.events import Action

from shared.actions.keys import ALL_MODIFIERS

from .reasons import REFUSAL_CODES, TIMING_ERRORS
from .contract import Interrupted, Refused, TargetChanged


_NAMES = frozenset(("clear_queue", "type", "key", "keydown", "keyup", "click", "mousedown",
                    "mouseup", "scroll", "mousemove", "sequence", "timeline"))
_OPERATIONS = _NAMES | {"down", "up", "move", "relative", "release", "delay"}


@dataclass(frozen=True, slots=True)
class InputObservation:
    action: Action  # Metadata only. The arguments, phase and offset are never forwarded.
    stage: Literal["queued", "running", "submit", "hook", "refusal", "finished"]
    category: str
    operation: str
    status: str
    reason: str
    started_ns: int
    ended_ns: int
    requested: int | None = None
    accepted: int | None = None


def metadata(action):
    name = action.name if type(action.name) is str and action.name in _NAMES else "invalid"
    return Action(action.action_id, action.generation, action.basis, name, "{}")


def key_category(key):
    if type(key) is int:
        return "button"
    if key in ("Left", "Right", "Up", "Down"):
        return "direction"
    if key == "space":
        return "space"
    return "modifier" if key in ALL_MODIFIERS else "key"


def category(name, steps):
    if name in ("sequence", "timeline"):
        return "compound"
    if name in ("keydown", "keyup", "key"):
        if not steps:
            return "key"
        chords = steps[0].chords
        if len(chords) != 1 or len(chords[0]) != 1:
            return "chord"
        return key_category(chords[0][0])
    if name in ("click", "mousedown", "mouseup"):
        return "button"
    return {"mousemove": "move", "scroll": "scroll", "type": "text"}.get(name, "invalid")


def outcome_reason(result):
    # Convert internal errors to a closed vocabulary. Do not log exception strings.
    reason = result.reason
    if reason == "queue cleared by model":
        return "queue_cleared"
    if reason.startswith("same key busy:"):
        return "same_key_backlog"
    if reason.startswith("keyboard delivery unknown:"):
        return "keyboard_unconfirmed"
    if reason in REFUSAL_CODES:
        return REFUSAL_CODES[reason]
    if reason in TIMING_ERRORS:
        return reason.replace(" ", "_")
    if reason.startswith("moveBy limited at display edge"):
        return "edge_limited"
    for marker, label in (("previous input in program failed", "previous_input_failed"),
                          ("missing previous input in program", "missing_predecessor"),
                          ("conflict", "conflict"), ("queue full", "capacity"),
                          ("capacity", "capacity"), ("typing cut", "cut"),
                          ("unauthorized", "authority"), ("target changed", "target_changed"),
                          ("timed out", "stream_timeout"), ("input stopped", "stopped"),
                          ("refused", "device_refused"), ("unknown", "unconfirmed"),
                          ("invalid", "invalid"), ("missing", "invalid")):
        if marker in reason:
            return label
    return "other" if reason else ""


class Observations:
    """No logger or background task. Bound the pending callback count even on a busy loop."""

    def __init__(self, loop, observe: Callable[[InputObservation], None]):
        self.loop, self.observe = loop, observe
        self.slots = BoundedSemaphore(256)
        self.dropped = self.errors = 0

    def _deliver(self, event):
        try:
            self.observe(event)
        except Exception:
            self.errors += 1
        finally:
            self.slots.release()

    def post(self, event):
        if not self.slots.acquire(blocking=False):
            self.dropped += 1
            return
        try:
            self.loop.call_soon_threadsafe(self._deliver, event)
        except RuntimeError:
            self.slots.release()
            self.dropped += 1

    def lifecycle(self, action, steps, stage, stamp, result=None):
        action = metadata(action)
        status = result.status if result else stage
        reason = outcome_reason(result) if result else ""
        self.post(InputObservation(action, stage, category(action.name, steps), action.name,
                                   status, reason, stamp, stamp))

    def refusal(self, action, operation, error: Refused):
        # This describes a single refused primitive. The normal terminal receipt
        # still decides whether other steps in this action already executed.
        stamp = perf_counter_ns()
        action = metadata(action)
        if type(operation) is not str or operation not in _OPERATIONS:
            operation = action.name
        reason = error.code if type(error) is Refused else "device_refused"
        self.post(InputObservation(action, "refusal", "check", operation,
                                   "refused", reason, stamp, stamp))

    def submit(self, action, kind, operation, count, invoke, permit):
        """A request begins only once the final permit succeeds. No callback before the OS."""
        started = None

        def authorized():
            nonlocal started
            permit()
            started = perf_counter_ns()

        try:
            result = invoke(authorized)
        except Exception as exc:
            ended = perf_counter_ns()
            entered = started is not None
            reason = "preflight"
            if isinstance(exc, TargetChanged):
                reason = "target_changed"
            elif isinstance(exc, Interrupted):
                reason = "authority"
            self.post(InputObservation(
                action, "submit", kind, operation, "unknown" if entered else "not_sent",
                "unconfirmed" if entered else reason, started or ended, ended,
                count if entered else 0, None if entered else 0))
            raise
        ended = perf_counter_ns()
        if operation == "paste_message":
            # A successful SendMessageTimeout only proves a return from that API.
            accepted, status, reason = None, "returned", "message_returned"
        elif type(result) is not int or not 0 <= result <= count:
            accepted, status, reason = None, "unknown", "invalid_count"
        elif result == count:
            accepted, status, reason = result, "accepted", ""
        elif result:
            accepted, status, reason = result, "partial", "short_write"
        else:
            accepted, status, reason = 0, "rejected", "os_rejected"
        self.post(InputObservation(action, "submit", kind, operation, status, reason,
                                   started or ended, ended, count, accepted))
        return result
