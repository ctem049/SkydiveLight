"""Media recovery is per track. Only transport failure ends the entire grant."""
import asyncio
from functools import partial
from collections.abc import Callable
from dataclasses import dataclass

from shared.events import AudioBoundary, MediaStatus, VideoGap
from shared.protocol.failures import MediaBackpressure

from ..capture import audio_source
from ..diagnostics import connection_failure, error_tag, video_event
from ..media import TransientEncodeError
from ..platform import Desktop, TransientCaptureError, UnexpectedVideoEnd
from .audio import AudioSender
from .authority import LocalAuthority
from .options import SessionPolicy
from .video import VideoSender


_VIDEO_STABLE_NS = 2_000_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackSignals:
    """Explicit handoff to the owner of the local grant and the event loop."""
    status: dict
    notify: Callable
    report: Callable[[AudioBoundary], None]
    update: Callable
    pause: Callable[[], None]
    finish: Callable[[Exception, str], None]


class MediaTracks:
    def __init__(self, desktop: Desktop, monitors, authority: LocalAuthority, lock,
                 policy: SessionPolicy, signals: TrackSignals, *, audio_enabled, wait_for_asr, meter):
        self.grant, self.desktop = authority.grant, desktop
        self.authority, self._lock, self.policy = authority, lock, policy
        self.signals = signals
        self.status = signals.status
        self.video = VideoSender(self.grant, desktop, monitors)
        self._video_retries = 0
        self._decoded_since = None
        self.audio = AudioSender(self.grant, desktop, clock=authority.clock, lock=lock,
                                 age_ms=policy.audio_max_age_ms, start_timeout=policy.audio_start_timeout,
                                 stall_timeout=policy.audio_stall_timeout, meter=meter)
        self._microphone = audio_source(desktop.capture) if self.grant.audio else None
        self.audio_on = self.grant.audio and audio_enabled
        self._wait_for_asr = wait_for_asr
        self._sending = None
        self._audio_epoch = 0
        self._asr = asyncio.Event()
        self._changed = asyncio.Event()

    def toggle_audio(self):
        """Called under the same lock as a hotkey or a local pause."""
        if not self.grant.audio or self.authority.revoked:
            return
        self.audio_on = not self.audio_on
        self._audio_epoch += 1
        mode = "paused" if self.authority.paused else "live"
        self._boundary(mode if self.audio_on else "muted")
        self.signals.notify(self._asr.clear)
        if not self.audio_on:
            self._microphone.stop_audio()
            if self._sending:
                self.signals.notify(self._sending.cancel)
        self.signals.notify(self._changed.set)

    def on_status(self, event: MediaStatus | VideoGap):
        if event.scope != self.grant.scope:
            return
        if isinstance(event, VideoGap):
            if self.video.gap(event.through_seq):
                self._decoded_since = None
                if self.grant.input:
                    self.desktop.input.video_gap(event.through_seq)
                if not self.video.blocked:
                    self._media("video", "stalled")
            return
        if event.source == "asr" and self.grant.audio and event.seq == self.audio.period:
            if event.status == "ready":
                self._asr.set()
            elif event.status == "incomplete":
                # The matching mute boundary may still receive a final timeout.
                self.signals.update(voice_notice="incomplete", speech_tail="")
            elif event.status in ("listening", "saved", "final") and self.audio_on:
                self.signals.update(voice_notice=event.status, speech_tail=event.speech_tail)
            elif event.status == "unavailable":
                with self._lock:
                    if self.audio_on:
                        self.toggle_audio()
                self._media("audio", "unavailable")
        elif event.source == "video" and self.grant.video:
            if event.status == "unavailable" and not self.video.blocked:
                self._decoded_since = None
                self._media("video", "stalled")
            elif event.status == "applied":
                self.signals.update(observed=event.seq)
            elif event.status == "ready":
                with self._lock:
                    blocked = self.video.blocked
                    recovered = self.video.confirm(event.frame_seq)
                if recovered:
                    if self._video_retries:
                        self._check_recovery(blocked, event.frame_seq)
                    self.signals.update(received=event.seq)
                    self._media("video", "live")

    def _check_recovery(self, was_blocked, seq):
        """Only sustained confirmations of fresh frames restore the retry budget."""
        now = self.authority.clock()
        if self._decoded_since is None or was_blocked:
            self._decoded_since = now
            video_event("decoded", self._video_retries, self.video.last_frame, decoded=seq)
        elif now - self._decoded_since >= _VIDEO_STABLE_NS:
            self._video_retries = 0

    def _media(self, source, state):
        if self.status.get(source) != state:
            self.status[source] = state
            self.signals.update(**{source: state})

    def _track_stopped(self, source, status):
        self._media(source, status)

    def _boundary(self, mode):
        period = self.audio.advance(self.authority.clock())
        if self.authority.paused:
            # The server retires pending edits on every paused microphone boundary.
            self.signals.notify(partial(self.signals.update, voice_notice=""))
        self.signals.notify(self.signals.report, AudioBoundary(self.grant.scope, period, mode, self.audio.seq))

    async def _deliver(self, link, source, packet):
        try:
            send = link.send_video if source == "video" else link.send_audio
            await send(packet)
            return True
        except MediaBackpressure:
            # Only the typed pre-submit refusal qualifies. A concurrent fatal
            # transport error still revokes this grant immediately.
            if (fatal := connection_failure(link)) is not None:
                self.signals.finish(fatal, source)
                return False
            if source == "video":
                self._media("video", "stalled")
            return None
        except Exception as exc:
            # A failed track alone need not kill its sibling. Never replay the
            # uncertain packet or reopen a capture as a result of an RTP error.
            fatal = connection_failure(link, exc)
            sibling = (self.grant.audio if source == "video"
                       else self.grant.video and not self.video.ended)
            if fatal is None and sibling:
                raise RuntimeError("media track send failed") from exc
            self.signals.finish(fatal or exc, source)
            return False

    async def watch_window(self, _link):
        minimized = self.desktop.minimized
        if minimized is None:
            return
        while not self.authority.revoked and not self.video.ended:
            hidden = minimized()
            with self._lock:
                changed = self.video.set_minimized(hidden, self.authority.clock())
            if changed:
                self._media("video", "minimized" if self.video.minimized else "recovering")
            await asyncio.sleep(.1)

    async def send_video(self, link):
        def sent():
            if self.status.get("video") in (None, "starting"):
                self._media("video", "sent")

        # Retry only classified capture/codec errors. Each open creates a
        # fresh encoder but the same capture owner and increasing source IDs.
        while not self.authority.revoked:
            retry = False
            status = "ended"
            reason, hresult = "stream_end", None
            try:
                await self.video.send(link, lambda: self.authority.revoked, sent, self._deliver)
            except Exception as exc:
                if connection_failure(link) is not None or isinstance(exc, (ConnectionError, BufferError)):
                    raise
                reason = error_tag(exc)
                hresult = getattr(exc, "hresult", None)
                status = "ended" if isinstance(exc, UnexpectedVideoEnd) else reason
                retry = (isinstance(exc, (TransientCaptureError, TransientEncodeError))
                         and self._video_retries < self.policy.video_retries)
            with self._lock:
                if self.authority.revoked:
                    return
                self.video.invalidate()
                if not self.authority.paused:
                    self.signals.pause()
            self._decoded_since = None
            if not retry:
                self.video.ended = True
                self._track_stopped("video", status)
                video_event("stopped", self._video_retries, self.video.last_frame, reason, hresult)
                return
            self._video_retries += 1
            self._media("video", "recovering")
            video_event("retry", self._video_retries, self.video.last_frame, reason, hresult)
            await asyncio.sleep(self.policy.retry_seconds)

    def _audio_live(self, level):
        self._media("audio", "live")
        if level is not None:
            self.signals.update(level=level)

    async def send_audio(self, link):
        attempts = 0
        while not self.authority.revoked:
            self._changed.clear()
            if not self.audio_on:
                if self.status.get("audio") != "unavailable":
                    self._media("audio", "off")
                attempts = 0
                await self._changed.wait()
                continue
            epoch = self._audio_epoch
            self._media("audio", "starting")
            self._sending = asyncio.create_task(self.audio.send(
                link, self._deliver, lambda: not self.authority.revoked and epoch == self._audio_epoch,
                self._asr if self._wait_for_asr else None, self._audio_live))
            try:
                await self._sending
                self._media("audio", "ended")
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling() or epoch == self._audio_epoch:
                    raise
            except Exception as exc:
                self._track_stopped("audio", error_tag(exc))
            finally:
                self._sending = None
                self.signals.update(level=0)
            if self._audio_epoch == epoch and not self.authority.revoked:
                with self._lock:
                    self._boundary("failed")
                    self._asr.clear()
                    attempts = 1 if self.audio.healthy >= 50 else attempts + 1
                    if attempts > self.policy.audio_retries:
                        self.audio_on = False
                if not self.audio_on:
                    await self._changed.wait()
                    attempts = 0
                    continue
                try:
                    await asyncio.wait_for(self._changed.wait(), self.policy.retry_seconds)
                except TimeoutError:
                    with self._lock:
                        if epoch == self._audio_epoch and not self.authority.revoked:
                            self._boundary("paused" if self.authority.paused else "live")
