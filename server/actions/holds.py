"""Predict explicit holds transactionally, independently of the model vocabulary."""

from shared.actions.commands import Timeline
from shared.actions.holds import transitions
from shared.actions.identity import action_number
from shared.actions.keys import guard_shortcut


def project(held, commands, label, policy):
    """Predict against dispatched controls only. Receipt history stays in HoldState."""
    trial = held.copy()
    if any(isinstance(step, Timeline) for step in commands):
        for step in commands:
            if isinstance(step, Timeline):
                trial = _project_timeline(trial, step.motions, label)
            elif any(down is None for down, _ in trial.values()):
                raise ValueError("uncertain modifier or button state")
        return trial
    active = {k for (_, k), (state, _) in held.items() if state}
    uncertain = {k for (_, k), (state, _) in held.items() if state is None}
    for key, state in transitions(commands, active, policy, uncertain=uncertain).items():
        kind = "button" if isinstance(key, int) else "key"
        trial[kind, key] = state, label
    return trial


class HoldState:
    """Keep dispatched effects until superseded by a definite device result."""

    def __init__(self):
        self._changes = {}

    def clear(self):
        self._changes.clear()

    def projection(self):
        result = {}
        for key, history in self._changes.items():
            last = next(reversed(history))
            result[key] = history[last][0], last
        return result

    def release_through(self, label):
        # Desktop allocates monotone op/N labels. Never discard a later press
        # because a cleanup receipt arrived after its dispatch.
        through = action_number(label)
        self._drop(lambda owner, seq: action_number(owner) <= through)

    def expire(self, through_seq):
        self._drop(lambda owner, seq: seq <= through_seq)

    def _drop(self, expired):
        for key, history in list(self._changes.items()):
            for owner, (_, seq) in list(history.items()):
                if expired(owner, seq):
                    del history[owner]
            if not history:
                del self._changes[key]

    def dispatch(self, trial, label, seq):
        for key, (down, owner) in trial.items():
            if owner == label:
                self._changes.setdefault(key, {})[label] = down, seq

    def settle(self, label, status, *, cleared=False):
        for key, history in list(self._changes.items()):
            if label not in history:
                continue
            if status == "not_sent":
                # The device explicitly did nothing. Earlier pending effects
                # can still resolve, including a down preceding this release.
                del history[label]
            else:
                # A newer outcome takes precedence even if reports reorder.
                while next(iter(history)) != label:
                    del history[next(iter(history))]
                if cleared and status in ("failed", "cancelled", "partial"):
                    del history[label]
                elif status != "completed":
                    history[label] = None, history[label][1]
                elif not history[label][0]:
                    del history[label]
            if not history:
                del self._changes[key]


def _project_timeline(held, motions, label):
    """Project persistent edges. Timed owners and early releases resolve on device."""
    trial = held.copy()
    end = 0
    ordered = []
    for m in motions:
        start = m.offset if m.offset is not None else end
        ordered.append((start, m))
        end = max(end, start + m.span_ms)
    for _, m in sorted(ordered, key=lambda row: row[0]):
        kind = m.kind
        if kind == "release":
            return {key: (False, label) for key in trial}
        if kind != "up":
            if any(state is None for state, _ in trial.values()):
                raise ValueError("uncertain modifier or button state")
            pressed = {key for (tag, key), (down, _) in trial.items() if tag == "key" and down}
            guard_shortcut(pressed, set(m.keys))
        for value in m.keys:
            key = ("button", int(value[-1])) if value.startswith("button") else ("key", value)
            down, _ = trial.get(key, (False, None))
            if kind == "up":
                if key in trial:
                    trial[key] = (False, label)
            elif down:
                raise ValueError("conflicting or uncertain hold")
            elif kind == "down":
                trial[key] = (True, label)
    return trial
