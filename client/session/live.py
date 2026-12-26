"""One local grant. None of the hardware safety operations depend on an async peer."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from threading import RLock
from time import perf_counter_ns

from shared.events import (Action, Control, Grant, MediaStatus, Overlay,
                           Receipt, SpeechAck, VideoGap)
from shared.protocol import ClientLink
from shared.protocol.captions import merge_caption
from shared.protocol.failures import SetupTimeout, StartupStopped

from ..diagnostics import cleanup_step, connection_failure, end_reason, error_tag, interrupted
from ..platform import Desktop
from .authority import LocalAuthority
from .options import DEFAULT_CHOICES, DEFAULT_POLICY, SessionCallbacks, SessionPolicy
from .tracks import MediaTracks, TrackSignals


class LiveSession:
    """Create a fresh session, desktop and transport for each local authorization."""

    def __init__(self, grant: Grant, desktop: Desktop, monitors, *,
                 opener: Callable[[Grant], Awaitable[ClientLink]],
                 callbacks: SessionCallbacks = SessionCallbacks(), audio_enabled=DEFAULT_CHOICES.audio_enabled,
                 clock=perf_counter_ns, wait_for_asr=DEFAULT_CHOICES.wait_for_asr,
                 policy: SessionPolicy = DEFAULT_POLICY):
        if grant.input and not grant.video:
            raise ValueError("desktop input requires a visual target")
        if grant.overlay and callbacks.show is None:
            raise ValueError("overlay authorized without a renderer")
        self.grant, self.desktop, self.opener = grant, desktop, opener
        self.clock = clock
        self.show, self.ack = callbacks.show, callbacks.speech_ack
        self._lock = RLock()
        self._loop = None
        self._opening = self._running = self._closed = False
        self._paused_opening = False
        self._connect_timeout = policy.connect_timeout
        self._bind, self._status = callbacks.bind_local, callbacks.status
        self._bind_annotations = callbacks.bind_annotations
        self._display_queue = deque(maxlen=64)
        self._display_ready = asyncio.Event()
        self._link = self._closing = None
        self._end_reason = self._end_error = None
        self._done = asyncio.Event()
        self._reports = asyncio.Queue(128)
        self._timeout = policy.close_timeout
        self.authority = LocalAuthority(grant, lambda: self.clock())
        self.status = {}
        signals = TrackSignals(status=self.status, update=self._update, notify=self._notify,
                               report=self._enqueue, pause=self.pause_input, finish=self._finish)
        self.tracks = MediaTracks(
            desktop, monitors, self.authority, self._lock, policy, signals,
            audio_enabled=audio_enabled, wait_for_asr=wait_for_asr, meter=callbacks.status is not None)
        self.controls = desktop.controls(self.local)

    def _claim(self, grant):
        with self._lock:
            if grant != self.grant or self.authority.revoked or self._loop is not None:
                raise PermissionError("one session per grant")
            self._loop = asyncio.get_running_loop()
            self._opening = True

    def _check_startup(self):
        if self.authority.revoked:
            raise StartupStopped(failed=bool(getattr(self.controls, "failure", None)),
                                 paused=self._paused_opening)

    async def _protect(self):
        if self._bind:
            self._bind(self.local)
        if not self.authority.revoked:
            await asyncio.to_thread(self.controls.start)
        self._check_startup()

    async def connect(self, grant: Grant) -> ClientLink:
        self._claim(grant)
        try:
            await self._protect()
            opening = asyncio.ensure_future(self.opener(grant))
            stopped = asyncio.create_task(self._done.wait())
            try:
                done, _ = await asyncio.wait((opening, stopped), timeout=self._connect_timeout,
                                             return_when=asyncio.FIRST_COMPLETED)
                self._check_startup()
                if not done:
                    raise SetupTimeout("opening")
                self._link = opening.result()
            finally:
                for task in (opening, stopped):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(opening, stopped, return_exceptions=True)
                if not opening.cancelled() and opening.exception() is None:
                    self._link = opening.result()
            self._check_startup()
            return self._link
        except BaseException as primary:
            with cleanup_step(primary, "session teardown"):
                await self.aclose()
            raise

    def _update(self, **changes):
        if self._status:
            try:
                self._status(**changes)
            except Exception as exc:
                self.status["display"] = error_tag(exc)

    def _notify(self, callback, *args):
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(callback, *args)

    def _enqueue(self, event):
        if self._reports.full():
            self._finish(BufferError("report queue full"))
        else:
            self._reports.put_nowait(event)

    def _finish(self, error=None, source="remote"):
        """First stop wins. Never replace a local emergency stop with teardown errors."""
        with self._lock:
            if self.authority.revoked:
                return
            self._end_error, self._end_reason = error, end_reason(error, source)
            self.revoke()

    async def _guarded(self, job, link, source="remote"):
        try:
            await job(link)
        except Exception as exc:
            error = connection_failure(link, exc)
            if error is None:
                # Record a driver/codec failure before TaskGroup cancellation revokes
                # the other tracks. Preserve the original exception for the caller.
                self._finish(exc, source)
                raise
            self._finish(error, source)

    def pause_input(self):
        self.local("pause")

    def revoke(self):
        self.local("revoke")

    def local(self, kind: str):
        """Called directly by the local emergency thread, even if asyncio is stalled."""
        with self._lock:
            if self.authority.revoked:
                return
            if kind == "video_failed":
                # A native producer may have to gate input from its own thread.
                self._finish(RuntimeError("video source lost"), "video")
                return
            if kind == "toggle_audio":
                self.tracks.toggle_audio()
                return
            if self._opening and kind == "pause":
                self._paused_opening = True
            event = self.authority.local(kind, opening=self._opening, blocked=self.tracks.video.blocked,
                                         advance=self.tracks.audio.advance)
            if event:
                self._apply(event, report=True)

    def _apply(self, event, *, report):
        kind = event.kind
        if kind in ("pause", "cancel", "resume"):
            self._notify(self._reset_notice)
        if kind == "revoke":
            self._end_reason = self._end_reason or "local"
            self.tracks.audio_on = False
            primary = self._end_error
            try:
                with cleanup_step(primary, "input stop"):
                    self.desktop.input.stop(event)
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    with cleanup_step(primary, "capture stop"):
                        self.desktop.capture.stop()
                finally:
                    self._notify(self._done.set)
            return
        try:
            self.desktop.input.stop(event)
        except Exception:
            self.revoke()
            raise
        self._notify(self._update_controls)
        if report:
            self._notify(self._enqueue, event)

    def _update_controls(self):
        self._update(manual=self.authority.manual, paused=self.authority.paused,
                     generation=self.authority.generation, changed_ns=self.authority.stamp)

    def _reset_notice(self):
        self._update(voice_notice="")

    def _remote(self, event: Control):
        with self._lock:
            accepted = self.authority.remote(event)
            if accepted is None:
                return
            if accepted.kind == "revoke":
                self._finish(connection_failure(self._link))
            else:
                self._apply(accepted, report=False)

    async def _commands(self, link):
        async for event in link.commands():
            if self.authority.revoked:
                break
            if isinstance(event, Control):
                self._remote(event)
            elif isinstance(event, (VideoGap, MediaStatus)):
                self.tracks.on_status(event)
            elif isinstance(event, Action):
                if event.basis.frame.scope == self.grant.scope:
                    self.desktop.input.submit(event)
            elif isinstance(event, Overlay):
                if self.grant.overlay and event.basis.frame.scope == self.grant.scope:
                    self._display(self.show, event)
            elif isinstance(event, SpeechAck):
                if self.grant.audio and self.ack and event.scope == self.grant.scope:
                    self._display(self.ack, event)
            else:
                raise ValueError("invalid server event")
        self._finish(connection_failure(link))

    def _display(self, notify, event):
        pending = self._display_queue
        if pending and (merged := merge_caption(pending[-1][1], event)):
            pending[-1] = notify, merged
            return
        if len(pending) == pending.maxlen:
            self.status["display"] = "overload"
            for index, (_, old) in enumerate(pending):
                if not isinstance(old, Overlay) or old.kind != "clear":
                    del pending[index]
                    break
            else:
                if not isinstance(event, Overlay) or event.kind != "clear":
                    return
        pending.append((notify, event))
        self._display_ready.set()

    async def _render(self, _link):
        while True:
            await self._display_ready.wait()
            notify, event = self._display_queue.popleft()
            if not self._display_queue:
                self._display_ready.clear()
            try:
                await asyncio.to_thread(notify, event)
            except Exception as exc:
                self.status["display"] = error_tag(exc)

    async def _receipts(self, link):
        completed = 0
        seen = {}
        async for receipt in self.desktop.input.receipts():
            if receipt.scope == self.grant.scope:
                if isinstance(receipt, Receipt):
                    key = receipt.generation, receipt.action_id
                    if key not in seen:
                        seen[key] = None
                        if len(seen) > 1024:
                            del seen[next(iter(seen))]
                        if receipt.status == "completed":
                            completed += 1
                            self._update(completed=completed)
                        else:
                            self._update(input_issue=receipt.status, input_reason=receipt.reason)
                await link.report(receipt)
        if not self.authority.revoked:
            raise ConnectionError("executor stopped")

    async def _controls(self, link):
        while True:
            await link.report(await self._reports.get())

    @property
    def expired_audio(self):
        return self.tracks.audio.expired

    async def _video(self, link):
        # Only the video track depends on its codec. Keep the same startup deadline.
        if self.authority.revoked:
            return
        if self.desktop.prepare:
            async with asyncio.timeout(self._connect_timeout):
                await self.desktop.prepare()
        if self.authority.revoked:
            return
        async with asyncio.TaskGroup() as group:
            group.create_task(self._guarded(self.tracks.watch_window, link, "video"))
            group.create_task(self._guarded(self.tracks.send_video, link, "video"))

    async def run(self, grant: Grant, link: ClientLink) -> None:
        injected = self._loop is None
        if injected:
            self._claim(grant)
            self._link = link
        elif self.grant != grant or self._link is not link or self._running or self._closed:
            raise PermissionError("one session per grant")
        self._running = True
        primary = None
        try:
            if injected:
                await self._protect()
            if grant.overlay and self._bind_annotations and getattr(link, "annotation_reports", False):
                self._bind_annotations(lambda state: self._notify(self._enqueue, state))
            with self._lock:
                self._opening = False
            async with asyncio.TaskGroup() as group:
                jobs = [(job, "remote") for job in (self._commands, self._controls, self._receipts, self._render)]
                if self.grant.audio:
                    jobs.append((self.tracks.send_audio, "audio"))
                if self.grant.video:
                    jobs.append((self._video, "video"))
                tasks = [] if self.authority.revoked else [
                    group.create_task(self._guarded(job, link, source)) for job, source in jobs
                ]
                try:
                    await self._done.wait()
                finally:
                    # Gate input before cancelling or joining any blocked transport.
                    self.revoke()
                for task in tasks:
                    task.cancel()
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                failure = primary if primary is not None else self._end_error
                with cleanup_step(failure, "session teardown"):
                    await self.aclose()
            finally:
                # A remote EOF can race the final transport error notification.
                if self._end_reason == "remote" and (failure := connection_failure(link)) is not None:
                    self._end_error, self._end_reason = failure, end_reason(failure)
                self.status["end_reason"] = self._end_reason
                self._update(end_reason=self._end_reason)
        if self._end_error is not None:
            raise interrupted(self._end_reason) from self._end_error

    async def aclose(self, link: ClientLink | None = None):
        """Also safe for failed connection attempts, before any media has started."""
        if self._closed:
            if self._closing is not None:
                await asyncio.shield(self._closing)
            return
        self._closed = True
        if link is None:
            link = self._link
        self._link = None
        errors = []
        for stop in (self.revoke, self.controls.stop):
            try:
                stop()
            except BaseException as exc:
                errors.append(exc)
        # Stop synchronously above. Cancellation or a second close must not detach
        # the bounded drains while native input may still be releasing keys.
        self._closing = asyncio.create_task(self._drain(link, errors))
        cancelled = None
        try:
            while not self._closing.done():
                try:
                    await asyncio.shield(self._closing)
                except asyncio.CancelledError as error:
                    cancelled = error
                except Exception:
                    break  # Consume the error once below, preserving caller cancellation.
            with cleanup_step(cancelled, "session drain"):
                self._closing.result()
            if cancelled is not None:
                raise cancelled
        finally:
            self._closing = None

    async def _drain(self, link, errors):
        # Failure of one closer must not cancel a sibling's key release.
        jobs = [asyncio.wait_for(asyncio.to_thread(self.controls.close), self._timeout),
                self.desktop.input.aclose()]
        if link is not None:
            jobs.append(asyncio.wait_for(link.close(), self._timeout))
        results = await asyncio.gather(*jobs, return_exceptions=True)
        # Concurrent close failures have always been reported as a group, even a single one.
        concurrent = [e for e in results if isinstance(e, BaseException)]
        if len(errors) == 1 and not concurrent:
            raise errors[0]
        if errors or concurrent:
            raise BaseExceptionGroup("session teardown", errors + concurrent)
