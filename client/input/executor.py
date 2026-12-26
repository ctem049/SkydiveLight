"""Local authority and one bounded, ordered device lane per grant."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from threading import Condition, Lock, Thread
from time import perf_counter_ns

from shared.events import Action, ActionProgress, Control, FrameRef, Grant, MotionReceipt

from ..defaults import MANUAL_PRIORITY
from .contract import (DEFAULT_INPUT, AuthorizedDevice, Binding, Device, FrameExpired, InputLimits, Interrupted,
                       decode, integer)
from .gate import InputGate
from .queue import InputQueue, StartRefusal
from .observations import InputObservation, Observations
from .runner import Runner, receipt
from .scheduler import Scheduler
from .stream import empty_terminal, fingerprint, fragment, text_bytes


# Local receive silence, not an execution deadline for text already being typed.
STREAM_IDLE_NS = 12_000_000_000

# Only native backends share physical input. A stalled worker retains its local
# domain until it has really exited, even when its grant has already ended.
_native_lock = Lock()
_native_workers: dict[tuple[str, str], Thread] = {}


class InputExecutor:
    """Construct on the receiving event loop. stop() also works from the hotkey thread."""

    @classmethod
    def native(cls, grant: Grant, device: AuthorizedDevice, *, input_domain="default", **settings):
        if grant.input and (type(getattr(device, "cleanup_failed", None)) is not bool
                            or not all(callable(getattr(device, method, None))
                                       for method in ("bind_submit", "cleanup_up"))):
            raise TypeError("native device requires final authorization and cleanup hooks")
        if not grant.input:
            return cls(grant, device, **settings)
        if type(input_domain) is not str or not input_domain.strip():
            raise ValueError("missing local input domain")
        domain = settings.get("options", DEFAULT_INPUT).platform, input_domain
        with _native_lock:
            for key, worker in tuple(_native_workers.items()):
                if not worker.is_alive():
                    del _native_workers[key]
            if domain in _native_workers:
                raise PermissionError("native input still active on this desktop")
            controller = cls(grant, device, **settings)
            _native_workers[domain] = controller._thread
            return controller

    def __init__(self, grant: Grant, device: Device, *, options=DEFAULT_INPUT,
                 limits: InputLimits = InputLimits(), manual_priority=MANUAL_PRIORITY, report_progress=False,
                 observe: Callable[[InputObservation], None] | None = None,
                 clock=perf_counter_ns, binding=Binding.make, timer=None, clear_queue=False, **limit_overrides):
        if limit_overrides:
            limits = replace(limits, **limit_overrides)
        if any(type(v) is not bool for v in (manual_priority, report_progress, clear_queue)):
            raise ValueError("manual priority, progress and clear_queue must be boolean")
        self._grant = grant
        self._clock = clock
        self._options = options
        self._report_progress = report_progress
        self._queue = InputQueue(limits)
        self._gate = InputGate(grant, limits.frame_capacity, manual_priority)
        self._loop = asyncio.get_running_loop()
        self._out = asyncio.Queue()
        self._pending_reports = self._pending_terminal = 0
        self._lock = Condition()
        self._timer = timer
        self._timer_error = None
        self._binding = binding
        self._ticket = 0
        self._cleanup = self._failed = False
        self._allow_clear = clear_queue
        self._clears = {}
        self._presses = {}
        self._observations = Observations(self._loop, observe) if observe is not None else None
        self._runner = Runner(device, options, self._wait, self._changed,
                              observations=self._observations)
        self._delivery = None
        self._verifying = {}
        if (grant.input or self._observations) and hasattr(device, "bind_observe"):
            self._delivery = device.bind_observe(self._observations, self._current_action)
        self._thread = Thread(target=self._work, name="local-input", daemon=True)
        self._thread.start()

    def _current_action(self):
        job = self._runner.job
        return job.action if job else None

    @property
    def observation_drops(self):
        return self._observations.dropped if self._observations else 0

    @property
    def observation_errors(self):
        return self._observations.errors if self._observations else 0

    @property
    def generation(self):
        with self._lock:
            return self._gate.generation

    @property
    def held(self):
        with self._lock:
            return frozenset(self._presses)

    @property
    def cleanup_failed(self):
        with self._lock:
            return self._failed

    def _changed(self, pressed, failed):
        with self._lock:
            # Admission only reads snapshots. Runner owns every physical edge.
            self._presses = pressed.copy()
            self._failed |= failed

    def _emit(self, result):
        # Include callbacks still waiting on the event loop. Terminal results
        # for admitted jobs always fit above the admission high-water mark.
        with self._lock:
            progress = isinstance(result, ActionProgress)
            if progress and self._pending_reports >= self._queue.limits.receipt_backlog:
                return
            try:
                self._loop.call_soon_threadsafe(self._out.put_nowait, result)
            except RuntimeError:
                if self._loop.is_closed() and self._gate.closed:
                    return
                raise
            if result is not None:
                self._pending_reports += 1
                if not progress:
                    self._pending_terminal += 1

    def _progress(self, work, stage):
        if not (self._report_progress or self._observations):
            return
        a, stamp = work.job.action, perf_counter_ns()
        if self._observations:
            self._observations.lifecycle(a, work.job.steps, stage, stamp)
        if self._report_progress:
            work.progress = ActionProgress(self._grant.scope, a.action_id, a.generation,
                                           stage, stamp)
            self._emit(work.progress)

    async def receipts(self):
        """One consumer per grant. Drain through the terminal sentinel after close."""
        while (result := await self._out.get()) is not None:
            with self._lock:
                self._pending_reports -= 1
                if not isinstance(result, ActionProgress):
                    self._pending_terminal -= 1
            yield result

    def bind(self, frame: FrameRef, monitors):
        """Register a sent observation, in send order. Never infer basis from latest."""
        bound = self._binding(frame, monitors)
        if bound.frame != frame:
            raise ValueError("mapping does not match source frame")
        with self._lock:
            accepted, changed = self._gate.bind(bound)
            if changed:
                self._invalidate()
            return accepted

    def _denied(self, action):
        return self._failed or self._gate.denied(action)

    def _terminal(self, action, steps, result):
        """One event and one delivery per decision. Replays use _emit only."""
        if self._observations:
            self._observations.lifecycle(action, steps, "finished", result.ended_ns, result)
        self._emit(result)

    def _reject(self, action, digest, reason, total=None):
        result = receipt(action, "not_sent", reason, total)
        self._queue.history.remember(result, {fragment(action): digest})
        self._terminal(action, (), result)

    def _complete(self, work, result):
        """One retirement path for scheduled, immediate and cancelled work."""
        with self._lock:
            if (self._delivery and result.status == "completed" and not self._gate.closed
                    and self._delivery.awaiting(result.action_id)):
                # Only the terminal report is deferred. Other timers and releases
                # continue on the input thread, including while the UI loop is busy.
                work.chain.confirming += 1
                self._verifying[result.action_id] = perf_counter_ns() + 60_000_000, work, result
                return
            self._retire(work, result)

    def _settle_delivery(self, *, closing=False):
        now = perf_counter_ns()
        next_wait = None
        for key, (due, work, result) in tuple(self._verifying.items()):
            if not closing and due > now and self._delivery.awaiting(key):
                left = (due - now) / 1e9
                next_wait = left if next_wait is None else min(left, next_wait)
                continue
            del self._verifying[key]
            work.chain.confirming -= 1
            self._retire(work, result)
        return next_wait

    def _retire(self, work, result):
        if self._delivery and self._delivery.finish(result.action_id) and result.status == "completed":
            # A native count alone cannot confirm these operations. Keep counts
            # conservative for mixed plans without guessing which member failed.
            if isinstance(result, MotionReceipt):
                result = replace(result, members=("uncertain",) * len(result.members))
            result = replace(result, status="unknown", confirmed=0, uncertain=result.total,
                             reason="keyboard delivery unknown: missing system callback; do not replay")
        result = self._queue.retire(work, result)
        if result is not None:
            self._terminal(work.job.action, work.job.steps, result)

    def submit(self, action: Action) -> None:
        """Called in reliable channel order. Parsing and digesting never hold the stop lock."""
        frame = action.basis.frame
        if frame.scope != self._grant.scope:
            return
        if not isinstance(action.action_id, str) or not action.action_id:
            raise ValueError("missing action id")
        if type(action.phase) is not str or type(action.offset) is not int:
            raise ValueError("invalid fragment envelope")
        digest = fingerprint(action)
        with self._lock:
            if self._gate.closed:
                return
            if action.action_id in self._clears:
                # A retry during cleanup shares the original terminal result.
                return
            if self._pending_terminal + len(self._clears) >= self._queue.limits.receipt_backlog:
                # No reliable return channel. Revoke locally before notifying
                # the session, even if the caller does not handle overload.
                self.stop(Control(self._grant.scope, self.generation, "revoke"))
                raise BufferError("device receipt backlog exceeded")
            work = self._queue.active.get(action.action_id)
            bound = self._resolve(action, digest, work)
            if bound is None:
                return
            if action.name == "clear_queue":
                # _resolve checked the grant, basis, generation, replay and phase.
                # This fence must not compete for a slot in the FIFO it cancels.
                if (not self._allow_clear or type(action) is not Action
                        or action.arguments_json != "{}"):
                    self._reject(action, digest, "invalid device action")
                elif self._queue.expired(frame, self._clock()):
                    self._reject(action, digest, "observation expired")
                else:
                    self._clears[action.action_id] = action, digest
                    self._queue.last = None
                    self._invalidate("queue cleared by model")
                return
            ticket = self._ticket
        try:
            steps = () if empty_terminal(action) else decode(action, bound, self._options)
            size = text_bytes(steps)
        except (TypeError, ValueError, RecursionError):
            steps, size = None, 0

        with self._lock:
            if self._gate.closed or (work and self._queue.active.get(action.action_id) is not work):
                return
            if ticket != self._ticket or self._denied(action):
                if not work:
                    self._reject(action, digest, "input stopped")
                return
            if work:
                self._queue.extend(work, action, digest, steps, size)
                self._wake()
                return
            if steps is None:
                self._reject(action, digest, "invalid device action")
                return
            work, reason = self._queue.enqueue(action, digest, bound, ticket, steps, size,
                                               now=self._clock(), presses=self._presses)
            if reason:
                self._reject(action, digest, reason, sum(step.count for step in steps))
                return
            self._progress(work, "queued")
            self._wake()

    def _resolve(self, action, digest, work):
        """Under the admission lock, recover the original binding or retire the packet."""
        if work is not None:
            if work.duplicate(action, digest):
                if work.progress:
                    self._emit(work.progress)
                return
            if work.continuation(action):
                return work.job.binding
            if work.conflict:
                self._wake()
            return
        replay = self._queue.history.retired(action, digest)
        if replay is not None:
            self._emit(replay)
            return
        bound = None if self._failed else self._gate.binding_for(action)
        if bound is None:
            self._reject(action, digest, "unauthorized or unbound frame")
            return
        if (action.phase not in ("single", "begin") or action.offset != 0
                or action.phase == "begin" and action.name != "type"):
            self._reject(action, digest, "missing start or invalid phase")
            return
        return bound

    def _discard(self, work, reason="input stopped"):
        self._complete(work, receipt(work.job.action, "cancelled", reason, work.total))

    def _invalidate(self, reason="input stopped"):
        self._ticket += 1
        self._cleanup = True
        for work in self._queue.cancel():
            self._discard(work, reason)
        self._wake()

    def _finish_clears(self, labels, *, clean):
        """Only the worker can confirm that timers and assistant holds are gone."""
        with self._lock:
            for label in labels:
                action, digest = self._clears.pop(label)
                result = (receipt(action, "completed", total=1, confirmed=1) if clean else
                          receipt(action, "unknown", "queue cleanup uncertain", 1, 0, 1))
                result = replace(result, all_holds_released=clean)
                self._queue.history.remember(result, {fragment(action): digest})
                self._terminal(action, (), result)

    def video_gap(self, through_seq):
        """Invalidate only decisions and holds based on unavailable observations."""
        integer(through_seq, -1, 2**63 - 1)
        with self._lock:
            if self._gate.video_gap(through_seq):
                for work in self._queue.cancel(lambda w: w.job.binding.frame.seq <= through_seq):
                    self._discard(work)
                self._wake()

    def stop(self, control: Control) -> None:
        """Apply a local authority change before waking the worker."""
        with self._lock:
            if not self._gate.apply(control):
                return
            if control.kind not in ("manual", "handoff"):
                self._queue.timed_out.clear()
            self._invalidate()

    async def aclose(self):
        self.stop(Control(self._grant.scope, self.generation, "revoke"))
        await asyncio.to_thread(self._thread.join, self._queue.limits.shutdown_ms / 1000)
        if self._thread.is_alive():
            with self._lock:
                self._failed = True
            raise TimeoutError("native input worker did not exit")
        if self._observations is not None:
            # All call_soon_threadsafe deliveries are now queued. The join may
            # already have completed without giving this loop a turn to run them.
            await asyncio.sleep(0)
        if self._timer_error:
            raise RuntimeError("input timer cleanup failed") from self._timer_error

    def _stopped(self, job):
        return (job.ticket != self._ticket or self._denied(job.action)
                or job.expires_ns is not None and self._clock() >= job.expires_ns)

    def _stale(self):
        return [k for k, press in self._presses.items() if press.frame_seq <= self._gate.through_seq]

    def _wait(self, job, ms):
        deadline = perf_counter_ns() + int(ms * 1e6)
        while True:
            with self._lock:
                if job.ticket == self._ticket and job.binding.frame.seq <= self._gate.through_seq:
                    raise FrameExpired(self._gate.through_seq)
                if self._stopped(job) or (job.action.phase == "begin" and self._queue.stale(job, self._clock())):
                    raise Interrupted
                stale = self._stale()
                if not stale:
                    left = deadline - perf_counter_ns()
                    if left <= 0:
                        return
                    self._lock.wait(left / 1e9)
                    continue
            self._runner.release(stale)

    def _stream(self, work, result=None):
        if result is None:
            result = self._consume(work)
        if result is None or result.status == "completed":
            return result
        with self._lock:
            # Close before cleanup. A late commit cannot change the accepted tail.
            early = not work.stream.sealed
            if work.stream.reason and work.stream.reason != "typing cut":
                # Keep A10's already admitted, ordered release path on idle expiry.
                early = not any(item.owns_releases(self._presses) for item in self._queue.waiting)
            work.stream.seal("typing stopped")
            following = work.stream.following
            result = replace(result, total=work.total)
        if early and self._runner.pressed:
            return self._runner.reconcile(result, clear_all=True)
        if following and not result.confirmed:
            return self._runner.reconcile(result, skipped=following)
        return result

    def _consume(self, work):
        """Submit one ready batch. The worker alone owns all waits and idle deadlines."""
        job, stream = work.job, work.stream
        typed = bool(stream.idle_until_ns)
        with self._lock:
            if self._stopped(job):
                return receipt(job.action, "partial" if typed else "cancelled",
                               "input stopped", 1, 0, int(typed))
            if (stream.chunks or stream.following) and self._queue.stale(job, self._clock()):
                return receipt(job.action, "partial" if typed else "not_sent",
                               "observation expired", work.total, 0, int(typed))
            parts = stream.take()
            if not parts:
                if not stream.sealed:
                    raise RuntimeError("unready input selected")
                if stream.reason:
                    return receipt(job.action, "partial", stream.reason, 1, 0, 1)
                return receipt(job.action, "completed", total=1, confirmed=1)
        chunk = work.chunk(parts)
        size = text_bytes(chunk.steps)
        result = self._runner.run(chunk)
        with self._lock:
            self._queue.consumed(work, size)
        if result.status != "completed":
            if typed and result.status != "unknown":
                return replace(result, status="partial", confirmed=0, uncertain=1)
            return result
        stream.idle_until_ns = perf_counter_ns() + STREAM_IDLE_NS
        return None

    def _wake(self):
        self._lock.notify_all()
        if self._timer:
            self._timer.wake()

    def _close_timer(self):
        timer, self._timer = self._timer, None
        if timer is not None:
            try:
                timer.close()
            except Exception as error:
                # Never strand a held key or the last receipt behind timer cleanup.
                self._timer_error = error

    def _sleep(self, delay):
        """Called at lock depth one. A native wake is latched across unlock/wait."""
        timer = self._timer
        if delay is None or not timer or not timer.arm(min(delay, .008)):
            self._lock.wait(delay)
            return
        self._lock.release()
        try:
            ok = timer.wait()
        finally:
            self._lock.acquire()
        if not ok:
            self._close_timer()

    def _advance(self, work, scheduler):
        """Only a stream waiting for more text remains on the worker after this call."""
        reason = self._queue.start_refusal(work, self._runner.pressed, self._clock())
        result = receipt(work.job.action, "not_sent", reason.value, work.total) if reason else None
        if reason is StartRefusal.SIBLING:
            result = self._runner.reconcile(result, skipped=work.program)
            if result.holds_cleared:
                result = replace(result, status="cancelled")
        elif work.stream:
            result = self._stream(work, result)
            if result is None:
                return work
            if result.status == "completed" and work.program:
                result = None
            else:
                work.chain.focus = self._runner.focus

        if result is None:
            scheduler.submit(work)
        else:
            self._complete(work, result)

    def _dispatch(self, work, scheduler, suspended):
        runner = self._runner
        # Independent releases cannot steal the unfinished stream's focus.
        bypass = suspended is not None and suspended is not work
        if bypass:
            focus, previous = runner.focus, runner.last_type
        try:
            pending = self._advance(work, scheduler)
        except Exception:
            runner.broken = True
            runner.release()
            self._complete(work, receipt(work.job.action, "unknown", "input worker fault"))
            pending = None
        finally:
            if bypass:
                runner.focus, runner.last_type = focus, previous
        return suspended if bypass else pending

    def _wait_ready(self, scheduler, suspended, expired_through):
        """Hold the admission lock until a control change, timer or input needs service."""
        while not self._cleanup and self._gate.through_seq == expired_through:
            if self._gate.closed and suspended is None:
                break
            pending = self._settle_delivery() if self._verifying else None
            work, delay, cancelled = self._queue.select(
                scheduler, self._presses, suspended, stopped=self._stopped,
                clock=self._clock, idle_clock=perf_counter_ns)
            for queued in cancelled:
                self._complete(queued, receipt(queued.job.action, "cancelled",
                                               "previous typing timed out, reassess input", queued.total))
            if work is not None:
                if work is not suspended and (work.stream or not work.timed or work.scoped_release):
                    self._progress(work, "running")
                return work
            if pending is not None and (delay is None or pending < delay):
                delay = pending
            if delay == 0:
                break
            if suspended is None:
                self._sleep(delay)
            else:
                self._lock.wait(delay)
        return None

    def _work(self):
        runner = self._runner
        scheduler = Scheduler(runner, self._complete, on_start=self._progress,
                              same_key_wait_ms=self._queue.limits.same_key_wait_ms)
        expired_through = -1
        suspended = None
        try:
            while True:
                with self._lock:
                    work = self._wait_ready(scheduler, suspended, expired_through)
                    cleanup, self._cleanup = self._cleanup, False
                    clears = tuple(self._clears) if cleanup else ()
                    through = self._gate.through_seq
                    closed = self._gate.closed
                # Device calls and scheduled releases must run outside the admission lock.
                if cleanup:
                    scheduler.cancel("queue cleared by model" if clears else "authority changed")
                    if clears:
                        if suspended is not None:
                            suspended = self._dispatch(suspended, scheduler, suspended)
                        self._finish_clears(clears, clean=not runner.broken and not runner.pressed)
                elif through != expired_through:
                    scheduler.expire(through)
                    expired_through = through
                elif closed and suspended is None:
                    break
                elif work is not None:
                    suspended = self._dispatch(work, scheduler, suspended)
                else:
                    scheduler.poll()
                if runner.broken:
                    self.stop(Control(self._grant.scope, self.generation, "revoke"))
        finally:
            try:
                scheduler.cancel("grant ended")
            finally:
                with self._lock:
                    self._finish_clears(tuple(self._clears), clean=False)
                    self._settle_delivery(closing=True)
                    self._close_timer()
                self._emit(None)
