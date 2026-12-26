"""Route one grant's audio periods without replaying a packet or a paused draft."""
import asyncio
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from shared.events import AudioBoundary, Control, MediaStatus
from ..observation import Observation
from ..speech.pairing import valid_live
from .audio import AudioReader


@dataclass
class _Period:
    epoch: int
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(32))
    worker: asyncio.Task | None = None
    timer: asyncio.TimerHandle | None = None
    deadline: asyncio.TimerHandle | None = None
    through: int | None = None
    muted_at: int | None = None
    closed: bool = False
    draft: object = None
    waiting: deque = field(default_factory=deque)

    def end(self):
        if self.timer:
            self.timer.cancel()
        if not self.closed:
            self.closed = True
            if self.queue.full():
                self.queue.get_nowait()
            self.queue.put_nowait(None)

    def cancel(self):
        self.end()
        if self.deadline:
            self.deadline.cancel()
        if self.worker and not self.worker.done():
            self.worker.cancel()


class SpeechPeriods:
    def __init__(self, harness, recognizer, notify=None, *, drain_seconds=.25, final_seconds=None):
        self.harness, self.recognizer, self.notify = harness, recognizer, notify
        self.scope = harness.grant.scope
        self.drain_seconds = drain_seconds
        self.final_seconds = (getattr(recognizer, "final_timeout", 5.) + .25
                              if final_seconds is None else final_seconds)
        self.epoch, self.paused, self.muted = 0, False, False
        self.saved = None
        self.periods = {}
        self.future = deque(maxlen=16)
        self.tasks = set()
        self.eof = False

    def _publish(self, period, item):
        if self.harness.revoked:
            return
        if next(iter(self.periods), None) == period.epoch:
            self.harness.ingest(Observation(None, (item,), ""))
        else:
            # Decode a reopened microphone immediately, but don't let the
            # newer transcript overtake a just-muted utterance.
            waiting = period.waiting
            if (waiting and waiting[-1].utterance_id == item.utterance_id
                    and waiting[-1].kind in ("draft", "correction")):
                waiting.pop()
            waiting.append(item)

    def _withdraw(self, period):
        draft = period.draft
        if draft:
            self._publish(period, replace(draft, revision=draft.revision + 1, kind="retract", text=""))
            period.draft = None

    def _stop(self):
        for period in self.periods.values():
            period.cancel()
            self._withdraw(period)
        self.periods.clear()

    def _start(self):
        if self.eof or self.muted or self.epoch in self.periods:
            return
        # Bound rapid toggle storms independently of the lifetime of a grant.
        if len(self.periods) >= 4:
            self._expire(next(iter(self.periods.values())))
        p = self.periods[self.epoch] = _Period(self.epoch)
        p.worker = asyncio.create_task(self._recognize(p))
        self.tasks.add(p.worker)
        p.worker.add_done_callback(self.tasks.discard)
        p.worker.add_done_callback(lambda _: self._flush())
        for _ in range(len(self.future)):
            self.feed(self.future.popleft())

    def _flush(self):
        while self.periods:
            p = next(iter(self.periods.values()))
            while p.waiting:
                self._publish(p, p.waiting.popleft())
            if p.through is None or not p.worker.done():
                break
            self._withdraw(p)
            p.cancel()
            del self.periods[p.epoch]

    def change(self, event):
        if isinstance(event, Control):
            if event.kind not in ("pause", "resume", "cancel"):
                return
            epoch = event.audio_epoch if event.audio_epoch is not None else self.epoch + 1
            if epoch <= self.epoch:
                self._stop()
                self.saved, self.muted = None, True
                return
            self._stop()
            if event.kind == "resume" and self.paused:
                if self.saved is not None:
                    self.harness.ingest(Observation(None, (self.saved,),
                        "User confirmed this instruction on resume. It supersedes conflicting earlier "
                        "instructions. Check the current screen before acting.", confirmed_edit=True))
                else:
                    self.harness.ingest(Observation(None, (), "Resumed. Continue the last confirmed task."))
            self.saved = None
            self.paused = self.harness.paused
        elif isinstance(event, AudioBoundary):
            if event.epoch <= self.epoch:
                return
            if self.paused:
                # An explicitly cancelled recording must not be finalized by
                # the ordinary microphone drain or resurrect an older final.
                self.saved = None
                self._stop()
                self.muted = event.mode != "paused"
                self.epoch = event.epoch
                self._start()
                return
            if event.mode == "muted":
                p = self.periods.get(self.epoch)
                self.muted, self.epoch = True, event.epoch
                if p:
                    p.through = event.through_seq
                    p.muted_at = event.epoch
                    loop = asyncio.get_running_loop()
                    p.timer = loop.call_later(self.drain_seconds, p.end)
                    p.deadline = loop.call_later(self.drain_seconds + self.final_seconds, self._expire, p)
                    self._flush()
                return
            # A replacement without a mute boundary has no authorized tail.
            if event.mode == "failed" or self.epoch in self.periods:
                self._stop()
            self.muted = event.mode == "failed" or (event.mode == "paused") != self.paused
            epoch = event.epoch
        self.epoch = epoch
        self._start()

    def _expire(self, p):
        if self.periods.get(p.epoch) is not p:
            return
        # Only the most recent mute may still own the visible status.
        if self.muted and p.muted_at == self.epoch:
            self.harness.media["audio"] = "final_timeout"
            if self.notify and not self.harness.revoked:
                self.notify(MediaStatus(self.scope, "asr", "incomplete", self.epoch))
        p.cancel()
        self._withdraw(p)
        del self.periods[p.epoch]
        self._flush()

    def feed(self, packet):
        if packet.epoch > self.epoch:
            self.future.append(packet)
            return
        p = self.periods.get(packet.epoch)
        if not p or p.closed or p.through is not None and packet.seq > p.through:
            return
        if p.queue.full():
            p.queue.get_nowait()
        p.queue.put_nowait(packet)
        if packet.seq == p.through:
            p.end()

    async def _recognize(self, period):
        async def chunks():
            while (chunk := await period.queue.get()) is not None:
                yield chunk

        epoch = period.epoch

        def current():
            return self.periods.get(epoch) is period and not self.harness.revoked

        def status(value, text=""):
            if not current() or epoch != self.epoch:
                return
            if self.paused and value in ("listening", "incomplete"):
                self.saved = None
            if self.notify:
                self.notify(MediaStatus(self.scope, "asr", value, epoch, speech_tail=text[-80:]))

        failures = 0
        async with aclosing(AudioReader(chunks(), self.scope)) as reader:
            while current():
                try:
                    kwargs = {"status": status} if self.notify else {}
                    async with aclosing(self.recognizer.recognize(reader, **kwargs)) as events:
                        async for item in events:
                            if not current() or item.scope != self.scope:
                                continue
                            failures = 0
                            if epoch == self.epoch:
                                self.harness.media["audio"] = "live"
                            if self.paused:
                                if item.kind == "final" and valid_live(item):
                                    self.saved = item
                                    status("saved", item.text)
                                elif item.kind in ("draft", "correction", "retract"):
                                    self.saved = None
                                    status("listening", item.text)
                                continue
                            if item.kind in ("draft", "correction", "final", "retract"):
                                status("final" if item.kind == "final" else "listening", item.text)
                            period.draft = item if item.kind in ("draft", "correction") else None
                            self._publish(period, item)
                    return
                except Exception as exc:
                    if not current():
                        return
                    if epoch == self.epoch:
                        self.harness.media["audio"] = type(exc).__name__
                    self._withdraw(period)
                    failures += 1
                    if failures > 2 or period.through is not None:
                        period.end()
                        if self.notify and epoch == self.epoch:
                            self.notify(MediaStatus(self.scope, "asr", "unavailable", epoch))
                        return
                    await asyncio.sleep(.05 * failures)

    async def run(self, link):
        try:
            self._start()
            async for packet in link.audio():
                if packet.scope == self.scope:
                    self.feed(packet)
            for period in self.periods.values():
                period.end()
            if self.tasks:
                await asyncio.wait_for(asyncio.gather(*self.tasks, return_exceptions=True), self.final_seconds)
            self._flush()
            self.harness.media["audio"] = "eof"
        except Exception as exc:
            self.harness.media["audio"] = type(exc).__name__
        finally:
            self.eof = True
            self._stop()
            await asyncio.gather(*self.tasks, return_exceptions=True)
