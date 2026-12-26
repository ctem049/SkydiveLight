"""The only inference surface used by a Harness. See docs/interfaces.md."""

from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Protocol, runtime_checkable

from .events import Content, Delta, Finished, HistoryRef, Prefilled, ToolFragment, Update
from .options import Sampling, SessionOptions
from .requests import RGB, Capabilities


@runtime_checkable
class ImagePreparation(Protocol):
    """Optional extension. Submission never implies adoption or application."""

    def prepare_image(self, image: RGB) -> bool: ...


@runtime_checkable
class Generation(Protocol):
    """One logical request. Append and read concurrently on the same event loop."""

    @property
    def id(self) -> str: ...

    @property
    def closed(self) -> bool: ...

    async def wait_started(self) -> bool:
        """Before starting a reader, await first decoded tokens or termination. No token text."""
        ...

    def append(self, text: str = "", *, image: RGB | None = None,
               deadline_ns: int | None = None) -> Update:
        """Optional automatic observation deadline. BufferError leaves input with caller."""
        ...

    @property
    def result(self) -> Finished | None:
        """Final summary, including on cancellation or failure. None while pending."""
        ...

    def events(self) -> AsyncIterator[Content | ToolFragment | Finished]:
        """Business stream. Mutually exclusive with consuming diagnostic tokens."""
        ...

    def __aiter__(self) -> AsyncIterator[Delta]:
        """One ordered reader. Raw Delta is diagnostic only. Never execute token IDs."""
        ...

    async def cancel(self) -> None:
        """Stop delivery, discard unread output, leave dispatched actions to the Harness."""
        ...


@runtime_checkable
class InferenceSession(Protocol):
    """One authorization domain. Only one active turn at a time."""

    @property
    def sampling(self) -> Sampling: ...

    def turn(
        self, messages: Sequence[dict], *, images: Sequence[RGB] = (),
        tools: Sequence[dict] | None = None, options: SessionOptions | None = None,
    ) -> AbstractAsyncContextManager[Generation]:
        """Chat messages use ordered {"type": "image"} placeholders. No model markup."""
        ...

    def resume(
        self, history: HistoryRef, text: str = "", *, image: RGB | None = None,
        tool_results: Sequence[dict] = (), options: SessionOptions | None = None,
    ) -> AbstractAsyncContextManager[Generation]:
        """Append ordered role=tool results for Finished.committed_calls, then an observation."""
        ...

    async def prefill(
        self, messages: Sequence[dict], *, images: Sequence[RGB] = (),
        tools: Sequence[dict] | None = None,
    ) -> Prefilled:
        """Prime a candidate session. The one probe token cannot become an action."""
        ...

    async def catch_up(
        self, history: HistoryRef, messages: Sequence[dict], *, images: Sequence[RGB] = (),
    ) -> Prefilled:
        """Extend the latest successful candidate only. Never publish its probe."""
        ...

    def prepared(
        self, history: HistoryRef, *, options: SessionOptions | None = None,
    ) -> AbstractAsyncContextManager[Generation]:
        """Generate from a successfully prepared candidate without resending history."""
        ...


@runtime_checkable
class Engine(Protocol):
    @property
    def capabilities(self) -> Capabilities: ...

    def session(self, options: SessionOptions = SessionOptions()) -> InferenceSession:
        """Create fresh inference state. Never inherit another grant's cache identity."""
        ...
