"""Bounded, optional progress reports. Neither inference nor device delivery waits for them."""

import asyncio
from collections import deque
from dataclasses import dataclass

from shared.events import Scope, SpeechAck


@dataclass(frozen=True, slots=True)
class VoicePolicy:
    early: bool
    paired_early: bool
    capacity: int = 64

    def __post_init__(self):
        if type(self.early) is not bool or type(self.paired_early) is not bool:
            raise ValueError("invalid voice flags")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("invalid acknowledgement queue size")


class SpeechReceipts:
    def __init__(self, scope: Scope, policy: VoicePolicy):
        self.scope, self.policy = scope, policy
        self.reported = {}
        self.conflicts = deque(maxlen=policy.capacity)
        self._unsettled = set()
        self._epoch = 0
        self.pending = asyncio.Queue(policy.capacity)
        self.dropped = self.failed = self.delivered = 0

    def _conflict(self, event, reason):
        self.conflicts.append((event.request_id, event.revision, reason))

    def applied(self, request, revision, frame, observation, *, early):
        if early and (not self.policy.early or (observation.view and not self.policy.paired_early)):
            return
        for item in observation.speech:
            key = item.utterance_id, item.revision
            if item.kind == "retract" or item.scope != self.scope:
                continue
            event = SpeechAck(self.scope, *key, request, revision, frame, early)
            prior = self.reported.get(key)
            if prior:
                if (prior.request_id, prior.revision, prior.frame_seq) != (request, revision, frame):
                    self._conflict(prior, "revision_mismatch")
                if not early:
                    self._unsettled.discard(key)
                continue
            self.reported[key] = event
            if early:
                self._unsettled.add(key)
            if self.pending.full():
                evicted = self.pending.get_nowait()
                self.pending.task_done()
                self.dropped += 1
                old_key = evicted.utterance_id, evicted.speech_revision
                if self.reported.get(old_key) == evicted:
                    self.reported.pop(old_key)
                    self._unsettled.discard(old_key)
            self.pending.put_nowait(event)

    def finished(self):
        for key in self._unsettled:
            self._conflict(self.reported[key], "missing_terminal")
        self._unsettled.clear()
        self.reported.clear()

    def discard(self):
        self._epoch += 1
        self._unsettled.clear()
        self.finished()
        while not self.pending.empty():
            self.pending.get_nowait()
            self.pending.task_done()

    async def send(self, link):
        while True:
            event = await self.pending.get()
            epoch = self._epoch
            try:
                # Retry only this idempotent status, never the input or the action.
                for attempt in range(2):
                    if epoch != self._epoch:
                        break
                    try:
                        async with asyncio.timeout(1):
                            await link.dispatch(event)
                    except Exception as exc:
                        self.failed += 1
                        if attempt == 0:
                            await asyncio.sleep(.02)
                    else:
                        self.delivered += 1
                        break
            finally:
                self.pending.task_done()
