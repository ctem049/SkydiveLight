"""Dispatch admitted programs on one worker. Only Runner calls the device."""
import heapq
from collections import Counter
from dataclasses import dataclass, field, replace
from time import perf_counter_ns

from shared.actions.keys import ALL_MODIFIERS
from shared.events import FollowingAction
from .contract import FrameExpired, InputLimits, Interrupted, Refused, TargetChanged
from .reasons import refusal_reason, timing_reason
from .runner import receipt
from .stream import Work
from .timeline import MAX_EVENTS, expand, transition


@dataclass
class Batch:
    work: Work
    total: int
    focus: object = None
    completed: int = 0
    submitted: int = 0
    reason: str = ""
    note: str = ""
    skipped: set = field(default_factory=set)
    started: set = field(default_factory=set)
    after: set = field(default_factory=set)
    remaining: Counter = field(default_factory=Counter)
    fault: int | None = None
    late_ns: int = 0
    dispatched: bool = False

    def members(self):
        """Timed members can finish out of order. Never infer a completed prefix."""
        # The control protocol bounds variable-length tuples to 64 entries.
        if (not 2 <= self.total <= 64 or self.completed == self.total or self.work.stream
                or any(s.name == "type" for s in self.work.program)):
            return ()
        return tuple("uncertain" if i in self.started else
                     "not_sent" if i in self.remaining or i in self.skipped else "done"
                     for i in range(self.total))

    def retire(self, step, *, skipped=False):
        if skipped:
            self.skipped.add(step.index)
        self.remaining[step.index] -= 1
        if not self.remaining[step.index]:
            if step.index not in self.skipped:
                self.completed += 1
                self.started.discard(step.index)
            del self.remaining[step.index]
        return not self.remaining


class KeyBacklog(ValueError):
    """A projected queue delay, not an execution timeout."""

    def __init__(self, wait_ns, limit_ms):
        super().__init__(f"same key busy: projected wait {(wait_ns + 999999) // 1000000} ms exceeds {limit_ms} ms")


class Scheduler:
    """One clock per device. Tokens only track timers, Runner owns physical keys."""

    def __init__(self, runner, complete, *, clock=perf_counter_ns, on_start=None,
                 same_key_wait_ms=InputLimits().same_key_wait_ms):
        self.on_start = on_start
        self.same_key_wait_ms = same_key_wait_ms
        self.runner = runner
        self.complete = complete
        self.clock = clock
        self.queue = []
        self.jobs = {}
        self.sequence = 0

    def _finish(self, batch, state, reason="", *, cleared=False, abandon=False):
        r = self.jobs.pop(batch)
        # A partially emitted motion cannot be counted as wholly unsent.
        uncertain = min(r.total - r.completed, max(len(r.started), int(state == "unknown")))
        result = receipt(r.work.job.action, state, reason or r.note, r.total, r.completed, uncertain,
                         members=r.members(), fault=r.fault, late_ns=r.late_ns)
        r.work.chain.focus = r.focus
        if abandon:
            result = self.runner.abandon(result, r.work.program)
        self.complete(r.work, replace(result, all_holds_released=cleared))

    @staticmethod
    def _fences(steps):
        """Independent keys may overlap. Pointer paths and text must not interleave."""
        resources = set()
        for s in steps:
            if s.verb in ("move", "relative", "scroll"):
                resources.add("pointer")
            elif s.verb in ("down", "up"):
                k = s.args[0]
                resources.add("pointer" if k.startswith("button") else k)
        return resources

    def _order(self, receipt, first, steps):
        # An explicit release can preempt a timed tap. Its old timer is owner-scoped.
        if (
            not steps
            or not self.queue
            or first.kind in ("up", "release")
            or first.offset is not None
        ):
            return steps
        keys = self._fences(steps)
        end = steps[0].due
        # Limit only independent timed presses sharing a key. A motion group
        # remains indivisible. Never drop releases or reinterpret explicit at.
        work = receipt.work
        limited = (self.same_key_wait_ms is not None and work.standalone_timeline
                   and not isinstance(work.job.action, FollowingAction))
        taps = {s.args[0] for s in steps if s.verb == "down" and s.owner is not None
                and not s.explicit and not s.args[0].startswith("button")} if limited else set()
        busy_until = end
        for old in self.queue:
            shared = self._fences((old,))
            shortcut = old.owner is not None and bool(shared & ALL_MODIFIERS)
            if old.owner is not None and old.verb == "up" and old.args[0] in taps:
                busy_until = max(busy_until, old.due)
            if shortcut or keys & shared:
                receipt.after.add(old.batch)
                end = max(end, old.due)
        wait_ns = busy_until - steps[0].due
        if limited and wait_ns > self.same_key_wait_ms * 1_000_000:
            raise KeyBacklog(wait_ns, self.same_key_wait_ms)
        delay = end - steps[0].due
        return [replace(s, due=s.due + delay) for s in steps] if delay else steps

    def _retime(self, step, pressed_ns):
        # Base the requested duration on the locally accepted down. Never compress
        # a 150 ms tap to a down/up burst after dispatch or worker stalls.
        late = pressed_ns - step.due
        if (
            late <= 0
            or step.owner is None
            or any(
                s.owner == step.owner
                and (s.verb == "down" or (s.verb == "up" and s.due == step.due))
                for s in self.queue
            )
        ):
            return
        self._shift(step, late)

    def _shift(self, step, late):
        dependents = {step.batch}
        for number, r in self.jobs.items():
            if r.after & dependents:
                dependents.add(number)

        def adjusted(s):
            if s.batch not in dependents:
                return s
            # Absolute offsets are independent only within the same motion group.
            if (s.batch == step.batch and s.group == step.group
                    and (s.index < step.index or s.index != step.index and s.explicit)):
                return s
            return replace(s, due=s.due + late)

        self.queue = [adjusted(s) for s in self.queue]
        heapq.heapify(self.queue)

    def _preempt(self, steps):
        """Dry-run an immediate release. No state mutation until the entire plan validates."""
        held = self.runner.owners()
        keys = {s.args[0] for s in steps if s.verb == "up"}
        # Cancel future presses (and their paired timer/trajectory), never synthesize a
        # physical key-up for a key that was not pressed by this grant.
        future = {s.args[0] for s in self.queue if s.verb == "down"
                  and s.args[0] in keys and s.args[0] not in held}
        groups = {(s.batch, s.index) for s in self.queue
                  if s.verb == "down" and s.args[0] in future}
        # Stop later repeats of the same motion, preserving distinct later owners.
        groups.update(held[k][:2] for k in keys if held.get(k) is not None)
        remove = []
        for s in self.queue:
            if ((s.batch, s.index) in groups
                    and (s.owner is None or s.owner not in held.values())):
                remove.append(s)
            elif (s.verb == "up" and s.args[0] in keys
                  and s.owner == held.get(s.args[0])):
                remove.append(s)
            elif s.verb == "move" and s.owner and any(
                    held.get(k) == s.owner for k in keys):
                remove.append(s)
        for s in steps:
            if s.args[0] not in held and s.args[0] not in future:
                raise ValueError("control not held by this session")
        return [s for s in steps if s.args[0] in held], remove

    def _remove(self, removed):
        for s in removed:
            r = self.jobs[s.batch]
            r.reason = "released early"
            if r.retire(s, skipped=True):
                self._finish(s.batch, "partial" if r.submitted else "cancelled", r.reason)

    def _release_snapshot(self, work):
        """A capacity/age exception cannot acquire authority over a later press."""
        action = work.job.action
        keys = [key for key, press in work.releases.items() if self.runner.pressed.get(key) is press]
        if not keys:
            self.complete(work, receipt(action, "not_sent", "release ownership changed", 1))
            return
        # Never send a pending chord suffix without its modifier. If a new
        # sibling already went down, retain its own matching automatic up.
        owners = {work.releases[key].owner for key in keys} - {None}
        held = self.runner.owners()
        selected = {key if isinstance(key, str) else f"button{key}" for key in keys}
        explicit = {key for key in selected if held[key] is None}
        removed = []
        for step in sorted(self.queue):
            if (step.verb == "up" and step.owner is not None and step.args[0] not in selected
                    and held.get(step.args[0]) == step.owner):
                continue
            if step.verb == "down":
                explicit.discard(step.args[0])
            if (step.owner in owners
                    or (step.verb == "up" and step.owner is None and step.args[0] in explicit)):
                removed.append(step)
        retired = {step.order for step in removed}
        self.queue = [step for step in self.queue if step.order not in retired]
        heapq.heapify(self.queue)
        self.runner.release(keys)
        self._remove(removed)
        if self.runner.broken:
            result = receipt(action, "unknown", "release state unknown", 1, 0, 1)
        elif self.runner.pressed or self.queue:
            result = receipt(action, "partial", "newer input retained", 1, 0)
        else:
            result = receipt(action, "completed", "", 1, 1)
        self.complete(work, result)

    def submit(self, work):
        """Take ownership of the admitted suffix. A timer or this call finishes it, never both."""
        program = work.program
        if work.timed:
            try:
                self._schedule(work, program)
                return
            except KeyBacklog as error:
                result = receipt(work.job.action, "not_sent", str(error), work.total)
            except ValueError as error:
                result = receipt(work.job.action, "not_sent", timing_reason(error), work.total)
        elif work.stream is None:
            self.runner.focus = work.chain.focus
            result = self.runner.run(work.job, continuation=work.chain.focus is not None)
        else:
            result = self.runner.run(replace(work.job, steps=program), continuation=True)

        if work.stream:
            # The accepted text prefix has already completed as one logical operation.
            if result.status == "not_sent":
                result = self.runner.reconcile(result, skipped=program)
            status = result.status if result.status in ("completed", "unknown") else "partial"
            result = replace(result, status=status, total=work.total, confirmed=1 + result.confirmed)
        work.chain.focus = self.runner.focus if work.stream or program[-1].name == "type" else None
        self.complete(work, result)

    def _schedule(self, work, program):
        if work.scoped_release:
            self._release_snapshot(work)
            return
        self.sequence += 1
        batch = self.sequence
        typed = work.stream is not None
        r = Batch(work, work.total, self.runner.focus if typed else work.chain.focus, submitted=int(typed))
        now = self.clock()
        action = work.job.action
        if not isinstance(action, FollowingAction) or not action.same_clock or work.chain.origin_ns is None:
            work.chain.origin_ns = now
        origin = now
        if (offset := work.relative_offset) is not None:
            # Late admission shifts this step only. Keep its duration and the original
            # clock for future siblings, including when the first motion already ended.
            origin = max(work.chain.origin_ns, now - offset * 1_000_000)
            r.late_ns = origin - work.chain.origin_ns
        steps = expand(program, batch, origin, tap_ms=self.runner.options.tap_ms)
        motions = program[0].motions if len(program) == 1 else ()
        if motions and motions[0].kind == "release":
            self.cancel("release requested")
            if self.runner.broken:
                raise Refused
        if motions:
            steps = self._order(r, motions[0], steps)
        removed = []
        if motions and all(a.kind == "up" and not a.offset for a in motions):
            steps, removed = self._preempt(steps)
        if len(steps) + len(self.queue) - len(removed) > MAX_EVENTS:
            raise ValueError("event capacity")
        cancelled = {s.order for s in removed}
        kept = [s for s in self.queue if s.order not in cancelled]
        held = self.runner.owners()
        for step in sorted(kept + steps):
            transition(held, step)
        r.completed = r.total - len({s.index for s in steps})
        self._remove(removed)
        self.queue = kept + steps
        heapq.heapify(self.queue)
        self.jobs[batch] = r
        r.remaining.update(s.index for s in steps)
        if not steps:
            self._finish(batch, "completed")

    def expire(self, through):
        """A video gap invalidates only the timers and presses based on those frames."""
        stale = {b for b, r in self.jobs.items() if r.work.job.binding.frame.seq <= through}
        if stale:
            self.queue = [s for s in self.queue if s.batch not in stale]
            heapq.heapify(self.queue)
        self.runner.release_through(through)
        for batch in sorted(stale):
            state = "partial" if self.jobs[batch].submitted else "cancelled"
            self._finish(batch, "unknown" if self.runner.broken else state, "video gap")

    def cancel(self, reason, *, failed=None, unknown=False):
        self.queue.clear()
        self.runner.release()
        for batch, r in list(self.jobs.items()):
            status = "partial" if r.submitted else "cancelled"
            if batch == failed and not r.submitted:
                status = "failed"
            if self.runner.broken or (unknown and batch == failed):
                status = "unknown"
            self._finish(batch, status, reason, cleared=not self.runner.broken)

    def _refuse(self, failed, reason):
        """A definite local rejection invalidates siblings, not unrelated timers."""
        chain = self.jobs[failed].work.chain
        batches = [n for n, r in self.jobs.items() if r.work.chain is chain]
        self.queue = [s for s in self.queue if s.batch not in batches]
        heapq.heapify(self.queue)
        for n in batches:
            status = "failed" if n == failed else "cancelled"
            if self.jobs[n].submitted:
                status = "partial"
            self._finish(n, status, reason, abandon=True)

    def accepts(self, work):
        if work.chain.confirming and not work.scoped_release:
            return False
        # A mixed plan is serial with respect to other input. Only explicit
        # release of a timer is allowed to cross its text boundary.
        if not self.queue:
            return True
        if work.relative_offset is None and any(b.work.chain is work.chain for b in self.jobs.values()):
            return False
        return work.standalone_timeline and all(batch.work.standalone_timeline for batch in self.jobs.values())

    def _type(self, batch, step):
        """Reuse ordinary text execution, focus checks and partial-typing evidence."""
        operation, = step.args
        result = self.runner.timed_text(batch.work.job, operation, batch.focus)
        if result.status == "completed":
            batch.focus = self.runner.focus
            self._shift(step, max(0, self.clock() - step.due))
            return True
        # Text is a fence. No other input plan may interleave here.
        self.queue = [s for s in self.queue if s.batch != step.batch]
        heapq.heapify(self.queue)
        self.jobs.pop(step.batch)
        state = "partial" if batch.submitted and result.status != "unknown" else result.status
        result = replace(result, status=state, total=batch.total, confirmed=batch.completed)
        self.complete(batch.work, self.runner.abandon(result, batch.work.program))
        return False

    def remaining(self):
        return max(0, (self.queue[0].due - self.clock()) / 1e9) if self.queue else None

    def poll(self):
        """Process one due event, then give priority to revocation and release."""
        if not self.queue or self.remaining():
            return
        step = heapq.heappop(self.queue)
        r = self.jobs[step.batch]
        try:
            planned = self.runner.owners()
            emit = transition(planned, step)
            if emit and not r.dispatched and step.verb != "delay":
                r.dispatched = True
                if self.on_start and not r.work.stream:
                    self.on_start(r.work, "running")
            if step.verb == "type":
                if not self._type(r, step):
                    return
                r.submitted += 1
            elif emit:
                pressed = self.runner.timed(r.work.job, step, r.focus)
                if step.verb == "relative" and self.runner.motion_note:
                    r.note = self.runner.motion_note
                if step.verb in ("down", "move", "relative", "scroll"):
                    r.focus = None
                if step.verb not in ("release", "delay"):
                    r.submitted += 1
                    r.started.add(step.index)
                if step.verb == "down":
                    self._retime(step, pressed)
            else:
                r.reason = "superseded timer"
                r.skipped.add(step.index)
        except FrameExpired as expired:
            self.expire(expired.through)
            return
        except TargetChanged:
            r.fault = step.index + 1
            self._refuse(step.batch, "input target changed")
            return
        except Interrupted:
            self.cancel("input stopped")
            return
        except Refused as error:
            self.runner.report_refusal(r.work.job, step.verb, error)
            r.fault = step.index + 1
            self._refuse(step.batch, refusal_reason(error))
            return
        except Exception:
            r.fault = step.index + 1
            r.started.add(step.index)
            self.cancel("device result unknown", failed=step.batch, unknown=True)
            return
        if r.retire(step):
            self._finish(step.batch, "partial" if r.reason else "completed", r.reason)
