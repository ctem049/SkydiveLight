"""Local input authority. Called only while holding the executor condition lock."""
from shared.events import Control, Grant


class InputGate:
    def __init__(self, grant: Grant, capacity: int, manual_priority: bool):
        self.grant = grant
        self.capacity = capacity
        self.priority = manual_priority
        self.frames = {}
        self.last_seq = self.through_seq = self.change = -1
        self.layout = None
        self.generation = 0
        self.manual = self.paused = self.closed = False

    def bind(self, bound):
        """Return acceptance and whether the worker must retire an old layout."""
        frame = bound.frame
        if (self.closed or self.grant.video is not True or frame.scope != self.grant.scope
                or frame.seq <= self.through_seq):
            return False, False
        if frame.seq <= self.last_seq:
            return self.frames.get(frame.seq) == bound, False
        changed = self.layout is not None and self.layout != bound.layout
        if changed:
            self.frames.clear()
        self.layout = bound.layout
        self.last_seq = frame.seq
        self.frames[frame.seq] = bound
        if len(self.frames) > self.capacity:
            del self.frames[next(iter(self.frames))]
        return True, changed

    def denied(self, action):
        frame = action.basis.frame
        return (self.closed or self.paused or self.manual
                or self.grant.input is not True or self.grant.video is not True
                or self.grant.scope != frame.scope or self.generation != action.generation
                or self.change >= frame.captured_ns or self.through_seq >= frame.seq)

    def binding_for(self, action):
        """Resolve a new invocation against the exact observed frame under the gate lock."""
        basis = action.basis
        frame = basis.frame
        if (type(frame.seq) is not int or type(frame.captured_ns) is not int
                or type(frame.width) is not int or type(frame.height) is not int
                or type(action.generation) is not int or type(basis.revision) is not int
                or basis.revision < 0 or type(basis.request_id) is not str or not basis.request_id):
            return None
        bound = self.frames.get(frame.seq)
        if bound is None or bound.frame != frame or self.denied(action):
            return None
        return bound

    def video_gap(self, through_seq):
        if self.closed or through_seq <= self.through_seq:
            return False
        self.through_seq = through_seq
        return True

    def apply(self, control: Control) -> bool:
        if self.closed or control.scope != self.grant.scope:
            return False
        kind, generation, stamp = control.kind, control.generation, control.changed_ns
        if type(generation) is not int or generation < 0:
            return False
        if kind in ("manual", "handoff"):
            if (not self.priority or generation != self.generation
                    or type(stamp) is not int or stamp <= self.change):
                return False
            self.manual = kind == "manual"
            self.change = stamp
        elif kind in ("pause", "resume", "cancel", "revoke"):
            if kind != "revoke" and generation <= self.generation:
                return False
            self.generation = max(generation, self.generation)
            if kind == "resume":
                if type(stamp) is int and stamp >= 0:
                    self.change = max(stamp, self.change)
                else:
                    self.through_seq = max(self.through_seq, self.last_seq)
            if kind != "cancel":
                self.paused = kind != "resume"
            self.closed = kind == "revoke"
        else:
            return False
        return True
