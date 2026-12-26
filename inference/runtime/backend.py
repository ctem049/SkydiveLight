"""Internal port for an inference backend. The Harness only sees inference.api."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Protocol, runtime_checkable

from ..api import Capabilities, Progress, Sampling, Speculation, StreamPolicy
from ..models.base import OutputParser, Prompt, Template
from .continuation import Edit


@dataclass(slots=True)
class Pending:
    revision: int
    frame_seq: int | None
    progress: Progress = Progress()
    done: asyncio.Event = field(default_factory=asyncio.Event)
    deadline_ns: int | None = None
    notify: Callable[[int, Progress], None] | None = None

    def advance(self, progress: Progress):
        self.progress = progress
        if self.notify is not None:
            self.notify(self.revision, progress)

    async def wait(self):
        await self.done.wait()
        return self.progress

    def sent(self):
        self.advance(Progress("sent", monotonic_ns()))


@dataclass(frozen=True, slots=True)
class Options:
    sampling: Sampling
    rank: int
    salt: str
    streams: StreamPolicy = StreamPolicy(())
    render_state: object | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Sample:
    """An accepted token batch. A cut commits the NEXT revision after these tokens."""

    token_ids: tuple[int, ...]
    finish_reason: str | None
    next_revision: int | None = None
    edit: Edit = Edit()
    input_tokens: int | None = None
    cached_tokens: int | None = None
    speculation: Speculation | None = None
    vision: tuple[tuple[str, str | int], ...] = ()


class ContinuousBackend(Protocol):
    """One native stream for a single session and cache scope."""

    def claim(self) -> bool: ...
    async def close(self) -> None: ...
    def prepare_image(self, image, opts: Options) -> bool: ...
    def generate(
        self, prompts: AsyncGenerator[tuple[int, Prompt, Pending | None], None],
        request_id: str, opts: Options,
    ) -> AsyncGenerator[Sample, None]: ...


@runtime_checkable
class StreamFactory(Protocol):
    def open_stream(self) -> ContinuousBackend: ...


class Backend(Protocol):
    template: Template
    ranks: int
    capabilities: Capabilities

    def render_state(self, salt: str, rank: int) -> object | None: ...
    def parser(self, tools, *, streams: StreamPolicy) -> OutputParser: ...
    async def prefill(self, prompt: Prompt, opts: Options) -> tuple[int, int | None]: ...

    def generate(
        self, prompts: AsyncGenerator[tuple[int, Prompt, Pending | None], None],
        request_id: str, opts: Options,
    ) -> AsyncGenerator[Sample, None]: ...
