"""Per-authorization channel supervision and independent command delivery."""

import asyncio
from contextlib import aclosing

from shared.events import Action, ActionProgress, AnnotationState, AudioBoundary, Control, Grant, Receipt
from shared.protocol import ServerLink

from ..harness import Harness
from ..observation import Observer
from ..observation.live import Cadence, Schedule
from ..speech import Recognizer
from ..speech.receipts import SpeechReceipts, VoicePolicy
from .speech import SpeechPeriods
from .media import MediaReports, VideoReceiver


class LiveRuntime:
    def __init__(self, cadence: Cadence, *,
                 voice: VoicePolicy | None = None, video_timeout=3., media_reports=False):
        if not 0 < video_timeout < float("inf"):
            raise ValueError("invalid video timeout")
        self.video_timeout, self.media_reports = video_timeout, media_reports
        self.cadence = cadence
        self.voice = voice

    async def serve(self, grant: Grant, link: ServerLink, *, harness: Harness,
                    observer: Observer, speech: Recognizer) -> None:
        """Own the accepted link through setup, execution, cancellation and disconnect."""
        try:
            await self._run(grant, link, harness, observer, speech)
        finally:
            try:
                if harness.grant == grant:
                    harness.disconnect()
            finally:
                await link.close()

    async def _run(self, grant, link, harness, observer, speech):
        disconnected = asyncio.Event()
        actions = harness.actions
        reports = MediaReports()
        periods = SpeechPeriods(harness, speech, reports.notify if self.media_reports else None)
        video = VideoReceiver(harness, observer, reports, timeout=self.video_timeout,
                              enabled=self.media_reports)

        async def events():
            async for event in link.events():
                if event.scope != grant.scope:
                    continue
                if isinstance(event, ActionProgress):
                    actions.progress(event)
                elif isinstance(event, Receipt):
                    actions.record(event)
                elif isinstance(event, AnnotationState) and grant.overlay:
                    actions.annotations(event)
                elif isinstance(event, AudioBoundary) and grant.audio:
                    periods.change(event)
                elif isinstance(event, Control):
                    prior = harness.generation
                    await harness.control(event)
                    if grant.audio and harness.generation > prior:
                        periods.change(event)
                    if harness.revoked:
                        break
                elif event != grant:
                    break  # changing grants require a new authorization domain
            harness.disconnect()
            disconnected.set()

        async def deliver(lane):
            while True:
                generation, command = await lane.take()
                try:
                    if harness.deliverable(generation, command):
                        if isinstance(command, Action):
                            actions.dispatched(command)
                        await link.dispatch(command)
                    elif isinstance(command, Action):
                        reason = actions.input_block(command.basis.frame) or "video gap or stale generation"
                        actions.not_sent(command, reason)
                except Exception as exc:
                    if isinstance(command, Action):
                        actions.record(Receipt(grant.scope, command.action_id, generation,
                                               "unknown", None, type(exc).__name__))
                        raise  # delivery is uncertain, never replay a failed input
                    lane.finish(failed=True)
                    actions.display_error(type(exc).__name__)
                finally:
                    lane.finish()

        async def infer():
            async with aclosing(harness.run()) as stream:
                async for _ in stream:
                    pass
            disconnected.set()

        if harness.grant != grant or getattr(link, "grant", grant) != grant:
            raise ValueError("grant wiring mismatch")
        if self.media_reports and grant.video:
            harness.on_observed = video.observed
        harness.configure_observations(Schedule(self.cadence))
        if self.voice and grant.audio:
            harness.speech_receipts = SpeechReceipts(grant.scope, self.voice)
        async with asyncio.TaskGroup() as group:
            jobs = [events, infer, lambda: reports.send(link)]
            if grant.video:
                jobs.append(lambda: video.receive(link))
            if grant.audio:
                jobs.append(lambda: periods.run(link))
            tasks = [group.create_task(job()) for job in jobs]
            if harness.speech_receipts:
                tasks.append(group.create_task(harness.speech_receipts.send(link)))
            for lane in (harness.commands.input, harness.commands.overlay):
                tasks.append(group.create_task(deliver(lane)))
            await disconnected.wait()
            for task in tasks:
                task.cancel()
