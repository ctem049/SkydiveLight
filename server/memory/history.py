"""Semantic recovery, independent background compaction and atomic handoff."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from inference.api import Engine, InferenceSession, SessionOptions
from shared.events import Scope

from . import Checkpoint, Entry
from .journal import encode


def pack(entries):
    messages, images = [], []
    for entry in entries:
        content = entry.text
        if entry.image:
            images.append(entry.image)
            content = [{"type": "image"}]
            if text := entry.prompt:
                content.append({"type": "text", "text": text})
        message = {"role": entry.role, "content": content}
        if entry.tool_calls:
            message["tool_calls"] = [call.message() for call in entry.tool_calls]
        if entry.tool_call_id is not None:
            message["tool_call_id"] = entry.tool_call_id
        messages.append(message)
    return messages, images


@dataclass(frozen=True)
class Compression:
    threshold_tokens: int
    handoff_timeout: float
    summarize: Callable[[tuple[Entry, ...]], Awaitable[str]]
    accept: Callable[[tuple[Entry, ...], str], bool]

    def __post_init__(self):
        if (type(self.threshold_tokens) is not int or self.threshold_tokens <= 0
                or type(self.handoff_timeout) not in (int, float)
                or not math.isfinite(self.handoff_timeout) or self.handoff_timeout <= 0
                or not callable(self.summarize) or not callable(self.accept)):
            raise ValueError("invalid compression policy")


class Transcript:
    """One grant's ordered message ledger, shared by both candidate preparation paths."""

    def __init__(self, scope: Scope, engine: Engine, options: SessionOptions):
        self.scope, self.engine, self.options = scope, engine, options
        self.entries = []
        self.seq = self.generation = 0
        self.job = self.candidate = self.covered = self.ref = None
        self.failure = self.on_abandon = None
        self.tools = None
        self.instruction = None
        self.opening = ""
        self._staging = None
        self._closing = set()
        self.close_errors = 0

    @property
    def preparing(self):
        return self.job is not None and not self.job.cancelled()

    @property
    def handoff_timeout(self):
        return self.policy.handoff_timeout if self.policy else None

    def retire(self, session):
        """Retire a private model connection outside the live inference path."""
        close = getattr(session, "close", None)
        if close is None:
            return

        async def finish():
            try:
                await close()
            except Exception:
                self.close_errors += 1

        task = asyncio.create_task(finish())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    def abandon(self):
        if self.on_abandon:
            self.on_abandon()
        self.retire(self._staging)
        self._staging = None

    async def shutdown(self, current):
        await self.discard()
        self.retire(current)
        if self._closing:
            await asyncio.gather(*self._closing)

    def with_instruction(self, entries=None):
        entries = self.entries if entries is None else entries
        return [Entry("system", self.instruction), *entries] if self.instruction else entries

    def checkpoint(self):
        return Checkpoint(self.scope, self.generation, self.seq)

    def extend(self, entries):
        self.entries.extend(entries)
        self.seq += len(entries)


class History(Transcript):
    """Optional generic prefill using a caller-supplied summary provider."""

    def __init__(self, scope: Scope, engine: Engine, options: SessionOptions,
                 policy: Compression | None = None):
        super().__init__(scope, engine, options)
        if policy and not engine.capabilities.prefill_handoff:
            raise ValueError("engine lacks candidate prefill")
        self.policy = policy

    def complete(self, result, tools, *, terminal=None, feedback_pending=False):
        self.start(result.context_tokens, tools)

    def open_candidate(self, candidate, ref):
        return candidate.prepared(ref)

    def start(self, context_tokens, tools):
        if (not self.policy or self.job or context_tokens is None
                or context_tokens < self.policy.threshold_tokens or not self.entries):
            return
        self.tools = tools
        self.job = asyncio.create_task(self._prepare(self.checkpoint(), tuple(self.entries)))

    async def prepare(self, base: Checkpoint) -> InferenceSession:
        if base != self.checkpoint() or not self.policy:
            raise ValueError("stale or disabled checkpoint")
        return await self._prepare(base, tuple(self.entries))

    async def _prepare(self, base, original):
        summary = await self.policy.summarize(original)
        if (not isinstance(summary, str) or not summary.strip()
                or self.policy.accept(original, summary) is not True):
            raise ValueError("unapproved summary")
        # Retain the last actual view for text-only follow-ups.
        latest = next((e for e in reversed(original) if e.image), None)
        if self.opening:
            summary = encode(dict(opening=self.opening)) + "\n" + summary
        compact = [latest.with_image(summary) if latest else Entry("user", summary)]
        candidate = self.engine.session(options=self.options)
        self._staging = candidate
        messages, images = pack(self.with_instruction(compact))
        warmed = await candidate.prefill(messages, images=images, tools=self.tools)
        if warmed.history.frame_seq != (latest.image.seq if latest else None):
            raise ValueError("candidate lost basis")
        if self.generation != base.memory_generation:
            raise ValueError("expired candidate")
        self.base, self.compact = base, compact
        self.candidate, self.ref, self.covered = candidate, warmed.history, base
        await self._catch_up()
        return candidate

    async def _catch_up(self):
        while self.covered != self.checkpoint():
            target = self.checkpoint()
            if (not self.covered or target.memory_generation != self.covered.memory_generation
                    or target.history_seq <= self.covered.history_seq):
                raise ValueError("coverage discontinuity")
            delta = self.entries[-(target.history_seq - self.covered.history_seq):]
            messages, images = pack(delta)
            previous = self.ref
            warmed = await self.candidate.catch_up(previous, messages, images=images)
            if (self.ref is not previous or warmed.history.frame_seq !=
                    (images[-1].seq if images else previous.frame_seq)):
                raise ValueError("candidate lost coverage")
            self.ref, self.covered = warmed.history, target

    def activate(self, expected: Checkpoint, candidate: InferenceSession) -> bool:
        if (not self.job or not self.job.done() or self.job.cancelled()
                or self.job.exception() is not None or self.job.result() is not candidate
                or candidate is not self.candidate or not self.ref
                or expected != self.covered or expected != self.checkpoint()):
            return False
        tail = expected.history_seq - self.base.history_seq
        self.entries = self.compact + (self.entries[-tail:] if tail else [])
        self.generation += 1
        self.failure = None
        self._staging = None
        self._clear()
        return True

    async def stage(self):
        # Only called between requests after recording the fresh observation.
        if not self.job or not self.job.done():
            return None
        try:
            candidate = self.job.result()
            async with asyncio.timeout(self.policy.handoff_timeout):
                await self._catch_up()
            return self.checkpoint(), candidate, self.ref
        except Exception as exc:
            self.failure = type(exc).__name__
            self._clear()
            return None

    def _clear(self):
        self.abandon()
        self.job = self.candidate = self.ref = self.covered = self.compact = None

    async def discard(self):
        self.generation += 1
        if self.job:
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)
        self._clear()
