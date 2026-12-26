"""One device outcome per action, even when a stream contains many fragments."""
from collections import deque
from dataclasses import dataclass, field

from shared.events import Basis, MotionReceipt, Receipt
from .holds import HoldState
from .protocol import Prefix


def motion_details(result: MotionReceipt):
    """Expand only positions consistent with device totals, never guess the order."""
    if result.late_ns > 0:
        yield f"timed input admitted {result.late_ns / 1e6:.1f} ms late"
    members = result.members
    if not members:
        return
    if (len(members) != result.total or members.count("done") != result.confirmed
            or members.count("uncertain") != result.uncertain
            or any(s not in ("done", "uncertain", "not_sent") for s in members)
            or (result.fault is not None and (not 1 <= result.fault <= len(members)
                                              or members[result.fault - 1] == "done"))):
        yield "motion details inconsistent, check observation"
        return
    if result.fault is not None:
        yield f"fault at motion {result.fault}"
    for state in ("done", "uncertain", "not_sent"):
        ids = [str(i) for i, value in enumerate(members, 1) if value == state]
        if ids:
            yield f"motions {state.replace('_', ' ')} [{','.join(ids)}]"


@dataclass
class Call:
    name: str
    basis: Basis
    number: int
    generation: int
    details: list[str] = field(default_factory=list)
    interrupted_by: str = ""
    has_typing: bool = False
    preview: bool = False
    typing_id: str | None = None
    offset: int = 0
    stage: str = "pending"
    queued_ns: int | None = None
    started_ns: int | None = None
    summary: str = ""
    prefix: Prefix = field(default_factory=Prefix)
    operation: str = ""
    closed: bool = False
    failed: bool = False
    rejection: str = ""
    pending: set[str] = field(default_factory=set)
    results: set[str] = field(default_factory=set)
    unknown_time: bool = False
    ended_ns: int | None = None

    @property
    def label(self):
        return self.summary or self.operation or self.name


@dataclass
class FirstInput:
    """Only this turn's physical inputs. Pending IDs cannot outlive their turn."""
    pending: set[str] = field(default_factory=set)
    started_ns: int | None = None

    def track(self, label, plan):
        if self.started_ns is not None:
            return
        # A stand-alone delay has no visible effect and sends no running event.
        for op in plan.operations:
            if op.name != "timeline" or any(
                    (m.kind if not isinstance(m, dict) else m["kind"]) != "delay"
                    for m in op.args["motions"]):
                self.pending.add(label)
                return

    def started(self, label, stamp):
        if label not in self.pending or type(stamp) is not int or stamp < 0:
            return False
        self.started_ns = stamp
        self.pending.clear()
        return True

    def settle(self, receipt):
        # A client without progress may only supply a completion timestamp.
        if receipt.status in ("completed", "partial"):
            self.started(receipt.action_id, receipt.ended_ns)
        self.pending.discard(receipt.action_id)


class ActionLedger:
    def __init__(self, scope, recent_limit):
        self.scope = scope
        self.pending = {}
        self.outcomes = deque(maxlen=max(8, recent_limit))
        self.holds = HoldState()
        self.inflight = set()

    def register(self, call, label, projected):
        call.pending.add(label)
        self.pending[label] = call
        self.holds.dispatch(projected, label, call.basis.frame.seq)

    def dispatched(self, command):
        if call := self.pending.get(command.action_id):
            self.inflight.add(command.action_id)
            if call.summary and call.stage == "pending":
                call.stage = "dispatching"

    def unsent(self, action, reason):
        # Losing only a suffix cannot make an already submitted prefix unsent.
        if action.action_id in self.inflight:
            return None
        return Receipt(self.scope, action.action_id, action.generation, "not_sent", None, reason)

    def progress(self, event):
        call = self.pending.get(event.action_id)
        if not call or event.scope != self.scope or call.generation != event.generation:
            return
        if event.stage == "running" and call.started_ns is None:
            call.started_ns = event.changed_ns
            call.stage = "running"
            return True
        elif event.stage == "queued" and call.queued_ns is None:
            call.queued_ns = event.changed_ns
            if call.started_ns is None:
                call.stage = "queued"

    def record(self, receipt: Receipt) -> Call | None:
        call = self.pending.get(receipt.action_id)
        if (receipt.scope != self.scope or call is None
                or receipt.generation != call.generation):
            return
        self.inflight.discard(receipt.action_id)
        del self.pending[receipt.action_id]
        if receipt.all_holds_released and receipt.status != "completed":
            self.holds.release_through(receipt.action_id)
        self.holds.settle(receipt.action_id, receipt.status, cleared=receipt.holds_cleared)
        call.pending.remove(receipt.action_id)
        call.results.add(receipt.status)
        reason = " ".join(receipt.reason.split())
        if call.has_typing and any(c.isdigit() for c in reason):
            reason = "typing interrupted"  # never include device character progress
        self.outcomes.append((receipt.action_id, call.generation, receipt.status, reason))
        if reason and reason not in call.details:
            call.details.append(reason)
        if not call.has_typing and isinstance(receipt, MotionReceipt):
            call.details.extend(motion_details(receipt))
        simple_success = (call.summary and receipt.status == "completed"
                          and receipt.total == receipt.confirmed == 1 and receipt.uncertain == 0)
        if not simple_success and not call.has_typing and receipt.total is not None:
            counts = (receipt.confirmed, receipt.uncertain, receipt.total)
            if (all(type(n) is int and n >= 0 for n in counts)
                    and receipt.confirmed + receipt.uncertain <= receipt.total):
                remaining = receipt.total - receipt.confirmed - receipt.uncertain
                call.details.append(f"{receipt.confirmed}/{receipt.total} operations confirmed, "
                                    f"{receipt.uncertain} uncertain, {remaining} not sent")
            elif (type(receipt.confirmed) is int and type(receipt.total) is int
                  and 0 <= receipt.confirmed <= receipt.total and receipt.uncertain is None):
                call.details.append(f"{receipt.confirmed}/{receipt.total} operations confirmed")
            else:
                call.details.append("operation breakdown unavailable")
        if receipt.ended_ns is not None:
            call.ended_ns = max(call.ended_ns or 0, receipt.ended_ns)
        else:
            call.unknown_time = True
        return call
