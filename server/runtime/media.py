"""Per-grant video continuity and coalesced status notifications."""
import asyncio

from shared.events import MediaStatus, VideoGap

from ..observation import Observation


class MediaReports:
    """At most one pending event per status. Video gaps take priority."""

    def __init__(self):
        self.pending = {}
        self.changed = asyncio.Event()

    def notify(self, event):
        if isinstance(event, VideoGap):
            key = "gap"
        elif event.source == "asr" and event.status in ("listening", "final", "saved", "incomplete"):
            key = "speech_preview"
        else:
            key = (event.source, event.status)
        self.pending[key] = event
        self.changed.set()

    def discard(self, source, status):
        self.pending.pop((source, status), None)

    async def send(self, link):
        while True:
            await self.changed.wait()
            while self.pending:
                key = "gap" if "gap" in self.pending else next(iter(self.pending))
                event = self.pending.pop(key)
                await link.dispatch(event)
            self.changed.clear()


class VideoReceiver:
    def __init__(self, harness, observer, reports, *, timeout, enabled):
        self.harness, self.observer = harness, observer
        self.scope, self.reports = harness.grant.scope, reports
        self.timeout, self.enabled = timeout, enabled
        self.floor = self.latest = -1
        self.decoded = self.applied = 0

    def invalidate(self, error):
        self.reports.discard("video", "ready")
        if self.floor < self.latest:
            self.floor = self.latest
            self.reports.notify(VideoGap(self.scope, self.latest))
        elif self.latest < 0 and self.enabled:
            self.reports.notify(MediaStatus(self.scope, "video", "unavailable", 0))
        self.harness.video_status(error, through_seq=self.latest)

    def observed(self, seq):
        self.applied += 1
        self.reports.notify(MediaStatus(self.scope, "video", "applied", self.applied, seq))

    async def receive(self, link):
        status = "eof"
        loop = asyncio.get_running_loop()
        timer = loop.call_later(self.timeout, self.invalidate, "first_frame_timeout")
        try:
            async for frame in link.video():
                if frame.frame.scope != self.scope or frame.frame.seq <= self.latest:
                    continue
                self.latest = frame.frame.seq
                try:
                    await self.observer.ingest(frame)
                    current = self.observer.select(after_seq=self.floor)
                    if current is None or current.source != frame.frame:
                        continue
                except Exception as exc:
                    self.invalidate(type(exc).__name__)
                    continue
                timer.cancel()
                timer = loop.call_later(self.timeout, self.invalidate, "stalled")
                self.reports.discard("video", "unavailable")
                self.harness.video_status(None)
                self.harness.ingest(Observation(current, (), ""))
                if self.enabled:
                    self.decoded += 1
                    self.reports.notify(MediaStatus(self.scope, "video", "ready", self.decoded, self.latest))
        except Exception as exc:
            status = type(exc).__name__
        finally:
            timer.cancel()
            self.invalidate(status)
