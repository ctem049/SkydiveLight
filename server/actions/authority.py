"""Which observations may authorize input. No scheduling, device calls or reporting."""
from shared.events import Control, FrameRef, Scope


class InputAuthority:
    def __init__(self, scope: Scope, manual_priority: bool):
        self.scope = scope
        if type(manual_priority) is not bool:
            raise ValueError("manual_priority must be boolean")
        self.manual_priority = manual_priority
        self.manual = False
        self.change_ns = self.resume_seq = -1
        self.paused = self.revoked = False
        self.generation = 0

    def ownership(self, control: Control) -> bool:
        stamp = control.changed_ns
        if (not self.manual_priority or self.revoked or control.scope != self.scope
                or control.generation != self.generation or control.kind not in ("manual", "handoff")
                or type(stamp) is not int or stamp <= self.change_ns):
            return False
        self.change_ns = stamp
        self.manual = control.kind == "manual"
        return True

    def input_block(self, frame: FrameRef) -> str | None:
        if self.revoked or self.paused or frame.scope != self.scope:
            return "input not authorized"
        if self.manual:
            return "user has control"
        if frame.captured_ns <= self.change_ns or frame.seq <= self.resume_seq:
            return "frame predates handoff"
        return None

    def advance(self, control: Control, through_seq: int) -> bool:
        if (self.revoked or control.scope != self.scope
                or (control.kind != "revoke" and control.generation <= self.generation)):
            return False
        if control.kind == "resume":
            if control.changed_ns is not None:
                self.change_ns = max(self.change_ns, control.changed_ns)
            else:
                # A resume without a timestamp fences off every earlier frame.
                self.resume_seq = max(self.resume_seq, through_seq)
        self.generation = max(self.generation, control.generation)
        self.revoked = control.kind == "revoke"
        if control.kind != "cancel":
            self.paused = control.kind != "resume"
        return True
