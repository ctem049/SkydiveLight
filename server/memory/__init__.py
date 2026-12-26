"""Semantic history and cutover policy. Token packing and KV storage belong to inference."""

from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from inference.api import Engine, Finished, Generation, HistoryRef, InferenceSession, RGB, SessionOptions
from shared.events import Scope

from ..tool import Tool


@dataclass(frozen=True)
class Entry:
    role: str
    text: str
    image: RGB | None = None
    tool_calls: tuple[Tool, ...] = ()
    tool_call_id: str | None = None
    confirmed: tuple[str, ...] = ()
    captured_ns: int | None = None

    @property
    def prompt(self) -> str:
        """Full turns, appends and resumes use the same original desktop clock."""
        if self.image is None or self.captured_ns is None:
            return self.text
        label = f"[Screen seq={self.image.seq} captured_ms={round(self.captured_ns / 1_000_000)}]"
        return "\n".join(filter(None, (self.text, label)))

    def with_image(self, text: str) -> "Entry":
        """Reuse only the picture and its origin, never the previous speech or tools."""
        return Entry("user", text, self.image, captured_ns=self.captured_ns)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    scope: Scope
    memory_generation: int
    history_seq: int


@runtime_checkable
class Memory(Protocol):
    """The foreground only inspects readiness and accepts a matching candidate."""
    scope: Scope
    engine: Engine
    options: SessionOptions
    instruction: str | None
    opening: str
    failure: str | None
    on_abandon: Callable[[], None] | None

    @property
    def handoff_timeout(self) -> float | None: ...
    @property
    def preparing(self) -> bool: ...
    def extend(self, entries: Sequence[Entry]) -> None: ...
    def with_instruction(self) -> list[Entry]: ...
    def complete(self, result: Finished, tools: Sequence[dict], *,
                 terminal: str | None = None, feedback_pending: bool = False) -> None: ...
    def checkpoint(self) -> Checkpoint: ...
    async def stage(self) -> tuple[Checkpoint, InferenceSession, HistoryRef] | None: ...
    def open_candidate(self, candidate: InferenceSession,
                       ref: HistoryRef) -> AbstractAsyncContextManager[Generation]: ...
    def activate(self, expected: Checkpoint, candidate: InferenceSession) -> bool:
        """At a safe boundary, swap only if identity, coverage and history still match."""
        ...
    def retire(self, session: InferenceSession) -> None: ...
    async def discard(self) -> None: ...
    async def shutdown(self, current: InferenceSession) -> None: ...


@runtime_checkable
class PrefillMemory(Memory, Protocol):
    """Optional direct probe for independent prefill validation."""
    async def prepare(self, base: Checkpoint) -> InferenceSession: ...
