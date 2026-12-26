"""Per-click local control handle. This module does not load a GUI or open a device."""

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum, auto
from threading import Lock, Thread
from time import monotonic, perf_counter_ns

from shared.events import AnnotationState, Grant, Overlay, SpeechAck
from shared.protocol.failures import error_tag

from ..diagnostics import END_REASONS
from client.defaults import PERSISTENT_MARKS
from ..session.options import SessionCallbacks
from ._display import Display


@contextmanager
def desktop_worker():
    """Keep readiness and the authorized session on the same socket-owning loop."""
    ready = Future()

    def run():
        try:
            with asyncio.Runner() as runner:
                loop = runner.get_loop()
                ready.set_result(loop)
                loop.run_forever()
        except BaseException as exc:
            if ready.done():
                raise
            ready.set_exception(exc)

    thread = Thread(target=run, name="DesktopIO")
    thread.start()
    loop = ready.result()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()


@dataclass(frozen=True, slots=True)
class VoiceReceipt:
    number: int
    event: SpeechAck
    elapsed_ms: int  # local receipt relative to authorization, not recognition latency


class Phase(Enum):
    """Only the local owner can transition the worker; media events cannot reopen it."""
    READY = auto()
    STARTING = auto()
    RUNNING = auto()
    STOPPING = auto()
    CLOSED = auto()


@dataclass(frozen=True, slots=True)
class Status:
    video: str = "starting"
    audio: str = "off"
    paused: bool = False
    manual: bool = False
    level: int | None = None
    generation: int = 0
    end_reason: str = ""
    received: int | None = None
    observed: int | None = None
    hz: float | None = None
    completed: int = 0
    input_issue: str = ""
    input_reason: str = ""
    issue_until: float = 0.
    voice_notice: str = ""
    speech_tail: str = ""
    notice_until: float = 0.
    speech_ack: tuple[VoiceReceipt, ...] = ()
    phase: Phase = Phase.READY
    error: str = ""

    @property
    def stopping(self):
        return self.phase is Phase.STOPPING

    @property
    def done(self):
        return self.phase is Phase.CLOSED


class SessionView:
    """One worker, one revocation latch and one latest snapshot per local grant."""

    def __init__(self, grant: Grant, *, selection=None, persistent_marks=PERSISTENT_MARKS, clock=monotonic):
        self.grant = grant
        self.selection = selection
        self.direct_game_mode = None
        self._clock, self._start_time = clock, clock()
        self._voices = {}
        self._number = 0
        self.display = Display(grant, persistent_marks=persistent_marks, clock=clock)
        self._lock = Lock()
        self._status = Status(audio="starting" if grant.audio else "off")
        self._changed_ns = -1
        self._local = None
        self._report_marks = None
        self._visible = ()
        self._task = None

    def snapshot(self) -> Status:
        # The UI never holds this lock while rendering or calling application code.
        with self._lock:
            return self._status

    def bind(self, local: Callable[[str], None]) -> None:
        """Bind before connecting. A stop that raced startup wins immediately."""
        if not callable(local):
            raise TypeError("expected a local control callback")
        with self._lock:
            if self._local is not None or self._status.done:
                raise RuntimeError("local control already bound or expired")
            self._local = local
            stopping = self._status.stopping
        if stopping:
            local("revoke")

    async def wait_for_discovery(self, job: Future):
        """Before bind, Stop may abandon an uninterruptible device list, never a live device."""
        pending = asyncio.wrap_future(job)
        self.bind(lambda _: pending.get_loop().call_soon_threadsafe(pending.cancel))
        try:
            return await pending
        except asyncio.CancelledError:
            if not self.snapshot().stopping:
                raise
            return None
        finally:
            with self._lock:
                self._local = None

    def _retire_feedback(self, status):
        """Called under the view lock. Keep counters and the original exit reason."""
        self._voices.clear()
        self._report_marks = None
        self._visible = ()
        return replace(status, voice_notice="", speech_tail="", level=None,
                       notice_until=0.)

    def stop(self) -> None:
        with self._lock:
            if self._status.stopping or self._status.done:
                return
            self._status = self._retire_feedback(replace(self._status, phase=Phase.STOPPING))
            local = self._local
        if local is not None:
            try:
                local("revoke")
            except Exception:
                # The device owner has its own finally. Wake it without retrying
                # an uncertain hardware transition or exposing callback details.
                with self._lock:
                    self._status = replace(self._status, error="RevokeError")
                    task = self._task
                if task is not None:
                    try:
                        task.get_loop().call_soon_threadsafe(task.cancel)
                    except RuntimeError:  # task exited during the callback
                        pass
        self.display.clear(close=True)

    def update(self, *, video=None, audio=None, paused=None, manual=None,
               received=None, observed=None, completed=None, input_issue=None, input_reason="",
               voice_notice=None, speech_tail="", hz=None, level=None,
               generation=None, changed_ns=None, end_reason=None) -> None:
        """Publish local facts only. Remote receipt is not model adoption."""
        changes = {}
        for key, value in (("video", video), ("audio", audio)):
            if value is not None:
                changes[key] = value if value in (
                    "live", "off", "starting", "sent", "stalled", "ended", "unavailable",
                    "recovering", "minimized") else "error"
        for key, value in (("paused", paused), ("manual", manual)):
            if type(value) is bool:
                changes[key] = value
        if self.grant.audio and voice_notice in ("incomplete", "saved", "listening", "final"):
            changes.update(voice_notice=voice_notice, speech_tail=speech_tail,
                           notice_until=self._clock() + 4)
        elif voice_notice == "" or changes.get("audio") in ("off", "ended", "unavailable", "error"):
            changes.update(voice_notice="", speech_tail="", notice_until=0.)
        if hz is not None:
            changes["hz"] = hz
        if input_issue in ("partial", "cancelled", "unknown", "not_sent", "failed"):
            changes.update(input_issue=input_issue, input_reason=input_reason, issue_until=self._clock() + 4)
        for key, value in (("received", received), ("observed", observed), ("completed", completed)):
            if type(value) is int and value >= 0:
                changes[key] = value
        with self._lock:
            before = self._status
            if before.done:
                return
            if end_reason in END_REASONS:
                if not before.end_reason:
                    changes["end_reason"] = end_reason
            if not self.grant.audio or changes.get("audio", before.audio) != "live":
                changes["level"] = None
            elif type(level) is int and 0 <= level <= 100:
                changes["level"] = level
            stale = ((type(changed_ns) is int and changed_ns < self._changed_ns)
                     or (type(generation) is int and generation < before.generation))
            if stale:
                changes.pop("manual", None)
                changes.pop("paused", None)
            elif type(generation) is int:
                changes["generation"] = generation
            current = replace(before, **changes)
            # Manual takeover and handback can coalesce before the event loop
            # publishes its next snapshot. The boundary still invalidates ink.
            if current.end_reason or current.stopping:
                current = self._retire_feedback(current)
                if current.end_reason and not before.end_reason:
                    self.display.clear(close=True)
            elif not stale and ((current.manual, current.paused, current.generation)
                    != (before.manual, before.paused, before.generation)
                    or type(changed_ns) is int and changed_ns > max(0, self._changed_ns)):
                self._changed_ns = changed_ns if type(changed_ns) is int else perf_counter_ns()
                self.display.clear(blocked=current.paused or current.manual,
                                   floor_ns=self._changed_ns)
            self._status = current

    def speech_ack(self, event: SpeechAck) -> None:
        if (not self.grant.audio or event.scope != self.grant.scope or not event.utterance_id
                or type(event.speech_revision) is not int or event.speech_revision < 0):
            return
        with self._lock:
            previous = self._voices.get(event.utterance_id)
            if (self._status.done or self._status.stopping or self._status.end_reason
                    or previous and previous.event.speech_revision >= event.speech_revision):
                return
            if previous is None:
                self._number += 1
            number = previous.number if previous else self._number
            self._voices[event.utterance_id] = VoiceReceipt(
                number, event, round((self._clock() - self._start_time) * 1000))
            if len(self._voices) > 64:
                del self._voices[next(iter(self._voices))]
            self._status = replace(self._status, speech_ack=tuple(self._voices.values()))

    def bind_annotations(self, report):
        with self._lock:
            if (self.grant.overlay and not self._status.stopping and not self._status.done
                    and not self._status.end_reason):
                self._report_marks = report

    def annotations(self, visible):
        """Only report actual canvas changes, independently of captions and input."""
        with self._lock:
            report = self._report_marks
            if (not report or not self.grant.overlay or self._visible == visible
                    or self._status.done or self._status.stopping):
                return
            disappeared = bool(set(self._visible).difference(visible))
            self._visible = visible
        report(AnnotationState(self.grant.scope, len(visible), disappeared))

    def show(self, event: Overlay) -> None:
        self.display.post(event)

    def clear(self) -> None:
        self.display.clear()

    def launch(self, start: "Start", *, loop=None) -> None:
        with self._lock:
            if self._status.phase is not Phase.READY:
                raise RuntimeError("use a fresh grant for each connection")
            self._status = replace(self._status, phase=Phase.STARTING)
        try:
            if loop is not None:
                job = self._run(start)
                try:
                    asyncio.run_coroutine_threadsafe(job, loop)
                except BaseException:
                    job.close()
                    raise
            else:
                Thread(target=lambda: asyncio.run(self._run(start)), name="skydivelight.session").start()
        except BaseException:
            self._finish("ThreadError")
            raise

    async def _serve(self, start: "Start") -> None:
        with self._lock:
            if self._status.phase is not Phase.STARTING:
                return
            self._task = asyncio.current_task()
            self._status = replace(self._status, phase=Phase.RUNNING)
        try:
            await start(self.grant, self)
        except BaseException:
            self.stop()
            raise

    async def _run(self, start: "Start") -> None:
        error = ""
        try:
            await self._serve(start)
        except BaseException as exc:
            # Never send raw transport, device or user content to the UI.
            error = error_tag(exc)
        finally:
            self._finish(error)

    def _finish(self, error: str) -> None:
        self.display.clear(close=True)
        with self._lock:
            self._local = self._task = None
            self._status = replace(self._retire_feedback(self._status), phase=Phase.CLOSED,
                                   error=self._status.error or error, audio="off", video="off", speech_ack=())


def callbacks_for(grant: Grant, view: SessionView) -> SessionCallbacks:
    """Project the approved view onto the sinks used by a single device session."""
    if isinstance(view, SessionView) and grant != view.grant:
        raise PermissionError("session view belongs to another grant")
    return SessionCallbacks(
        bind_local=view.bind, status=view.update,
        speech_ack=view.speech_ack if grant.audio else None,
        bind_annotations=view.bind_annotations if grant.overlay else None,
        show=view.show if grant.overlay else None)


Start = Callable[[Grant, SessionView], Awaitable[object]]
