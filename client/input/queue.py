"""Admission and accounting for one grant. All methods run under the executor lock."""
from collections import deque
from dataclasses import replace
from enum import StrEnum
from hashlib import blake2s

from shared.events import FollowingAction

from .contract import InputLimits
from .runner import Job
from .stream import Replay, TextStream, Work, owned_releases


def _request_key(action):
    return blake2s(action.basis.request_id.encode(), digest_size=16).digest()


class StartRefusal(StrEnum):
    OWNER = "release ownership changed"
    SIBLING = "previous input in program failed"
    FRAME = "observation expired"
    DEADLINE = "action expired"


class InputQueue:
    def __init__(self, limits: InputLimits):
        self.limits = limits
        self.history = Replay(limits.recent_capacity)
        self.active: dict[str, Work] = {}
        self.waiting: deque[Work] = deque()
        self.pending_bytes = 0
        self.timed_out = set()
        self.last = None
        self.frame_age = limits.frame_age_s and limits.frame_age_s * 10**9

    @property
    def available(self):
        return self.limits.max_pending_bytes - self.pending_bytes

    def accept(self, work, action, digest, steps, size):
        work.accept(action, digest, steps, size, self.available)
        self.pending_bytes += size

    def extend(self, work, action, digest, steps, size):
        """Appending never takes a second slot. A failed update seals the accepted prefix."""
        if steps is None:
            work.interrupt("invalid typing fragment")
            return
        try:
            self.accept(work, action, digest, steps, size)
        except BufferError:
            work.stream.seal("typing capacity exceeded")
        except ValueError:
            work.interrupt("typing offset or policy conflict")

    def consumed(self, work, size):
        work.pending -= size
        self.pending_bytes -= size

    def retire(self, work, result):
        """One terminal result per admitted object, independent of packet replays."""
        if self.active.get(result.action_id) is not work:
            return None
        if work.conflict and "conflict" not in result.reason:
            result = replace(result, reason=(result.reason + " action conflict ignored").strip())
        if result.status != "completed":
            work.chain.failed = True
        self.pending_bytes -= work.pending
        del self.active[result.action_id]
        self.history.remember(result, work.hashes)
        return result

    def expired(self, frame, now):
        return self.frame_age is not None and now - frame.captured_ns > self.frame_age

    def stale(self, job, now):
        # Cleanup jobs deliberately have no deadline, even on an old frame.
        return job.expires_ns is not None and self.expired(job.binding.frame, now)

    def start_refusal(self, work, presses, now):
        """Last ownership and deadline check before dispatch, never a new admission."""
        if work.reserved and not work.scoped_release and not work.owns_releases(presses):
            return StartRefusal.OWNER
        if work.chain.failed and not work.scoped_release:
            return StartRefusal.SIBLING
        # A submitted prefix needs partial accounting in the stream consumer.
        if work.stream and work.stream.idle_until_ns:
            return None
        if self.stale(work.job, now):
            return StartRefusal.FRAME
        if work.job.expires_ns is not None and now >= work.job.expires_ns:
            return StartRefusal.DEADLINE
        return None

    def enqueue(self, action, digest, bound, ticket, steps, size, *, now, presses):
        """Return one admitted job or a rejection reason. Never evict work to make room."""
        release = owned_releases(steps, presses)
        expired = self.expired(action.basis.frame, now)
        timed_out = bool(self.timed_out) and _request_key(action) in self.timed_out
        if not release and expired:
            return None, "observation expired"
        if not release and timed_out:
            return None, "previous typing timed out, reassess input"
        if size > self.available:
            return None, "input queue full"
        reserved = len(self.active) >= self.limits.capacity
        if reserved:
            # Reserve at most one additional release per assistant-owned control.
            if not release or any(w.releases.keys() & release.keys() for w in self.active.values()):
                return None, "input queue full"
        expires = None if release else now + self.limits.action_lifetime_s * 10**9
        if action.phase == "begin":
            # Reserve a tombstone before opening. Never evict a timed-out
            # request and accidentally admit its late Return or paste.
            if (len(self.timed_out) + len(self.active) >= self.limits.timeout_capacity
                    and len(self.timed_out) + sum(w.stream is not None for w in self.active.values())
                    >= self.limits.timeout_capacity):
                return None, "typing timeout history full, renew input authorization"
            stream = TextStream(TextStream.settings_for(steps[0]))
            # The first chunk belongs to the same buffer as all subsequent text.
            job = Job(replace(action, arguments_json="{}"), bound, (), ticket, expires)
            work = Work(job, stream)
        else:
            work = Work(Job(action, bound, steps, ticket, expires))
        if isinstance(action, FollowingAction):
            expected = action.after, action.basis, action.generation, ticket
            if not self.last or self.last[0] != expected or action.phase != "single":
                return None, "missing previous input in program"
            work.chain = self.last[1]
        self.accept(work, action, digest, steps, size)
        self.last = (action.action_id, action.basis, action.generation, ticket), work.chain
        work.releases = release
        work.reserved = bool(release) and (reserved or expired or timed_out)
        self.active[action.action_id] = work
        self.waiting.append(work)
        return work, None

    def cancel(self, predicate=None):
        """Remove only waiting jobs. The worker settles anything already in progress."""
        removed = []
        for _ in range(len(self.waiting)):
            job = self.waiting.popleft()
            if predicate is None or predicate(job):
                removed.append(job)
            else:
                self.waiting.append(job)
        return removed

    def timeout(self, work, presses):
        key = _request_key(work.job.action)
        self.timed_out.add(key)
        work.stream.seal("typing timed out, reassess input")

        def cancel_dependent(queued):
            if _request_key(queued.job.action) != key:
                return False
            if not queued.owns_releases(presses):
                return True
            # Admitted before the stall, now surviving only as a cleanup exception.
            queued.reserved = True
            return False

        return self.cancel(cancel_dependent)

    def take(self, scheduler, presses):
        if not self.waiting:
            return None
        if scheduler.accepts(self.waiting[0]):
            return self.waiting.popleft()
        for index, work in enumerate(self.waiting):
            if work.may_pass(None, presses):
                del self.waiting[index]
                return work
        return None

    def select(self, scheduler, presses, suspended, *, stopped, clock, idle_clock):
        """Under the admission lock, choose work, next wakeup and newly cancelled dependents."""
        if suspended is None:
            work = self.take(scheduler, presses)
            return work, None if work else scheduler.remaining(), ()
        stream = suspended.stream
        if stopped(suspended.job) or stream.chunks or stream.sealed:
            return suspended, None, ()
        remaining = stream.idle_until_ns - idle_clock()
        if remaining <= 0:
            return suspended, None, self.timeout(suspended, presses)
        # Action lifetime and idle timeout may use different clock origins.
        deadline = suspended.job.expires_ns
        if deadline is not None:
            remaining = min(remaining, deadline - clock())
            if remaining <= 0:
                return suspended, None, ()
        # An unfinished stream allows only an independent release at the FIFO head.
        if self.waiting and self.waiting[0].may_pass(suspended, presses):
            return self.waiting.popleft(), None, ()
        return None, remaining / 1e9, ()
