"""Pump logical output without waiting for desktop actions or UI consumers."""

import asyncio
from contextlib import aclosing
from secrets import token_hex
from time import monotonic_ns
from typing import TYPE_CHECKING

from ..api.events import Delta, Finished, Progress, Update
from .history import Recording
from .result import Accounting
from ..api.requests import RGB, check_update
from .backend import Pending

if TYPE_CHECKING:
    from .session import Session


class Turn:
    """Single asyncio consumer. No waiting on a GUI tool or callback in the model reader."""

    def __init__(self, session: "Session", prompt, tools, options, *, previous=None, frame_seq=None):
        self.id = token_hex(16)
        self._session = session
        self._seq = prompt.images[-1].seq if prompt.images else frame_seq
        self._previous = previous
        self._revision = 0
        self._tools = tools
        self._options = options
        self._mode = None
        self._account = Accounting(self.id, self._seq, options)
        self._record = Recording(prompt)
        self._result = None
        self._pending = None
        self._prepared_revision = None
        self._input = asyncio.Queue(maxsize=1)
        self._events = asyncio.Queue(maxsize=256)
        self._closed = False
        self._cancelled = False
        self._error = None
        self._started = asyncio.Event()
        self._task = asyncio.create_task(self._read(prompt))

    async def wait_started(self):
        await self._started.wait()
        return not self._error and not self._cancelled and self._account.rows[0].generated > 0

    @property
    def frame_seq(self):
        return self._seq

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def result(self) -> Finished | None:
        return self._result

    def _settle(self, reason):
        if self._result is not None:
            return
        history = None
        if reason == "stop" and (not self._tools or self._mode == "public"):
            template = self._session.backend.template
            prompt = self._record.complete(getattr(template, "eos", None))
            if prompt is not None:
                history = self._session._history.store(
                    prompt, self._tools, calls=self._account.committed,
                    previous=self._previous, frame_seq=self._seq)
        self._result = self._account.finish(reason, history)

    @property
    def vision_prefetch(self):
        return self._session.backend.capabilities.vision_prefetch

    def prepare_image(self, image: RGB) -> bool:
        if (self._closed or self._pending or self._prepared_revision == self._revision
                or not self.vision_prefetch):
            return False
        if not isinstance(image, RGB) or self._seq is not None and image.seq <= self._seq:
            return False
        if not self._session._stream.prepare_image(image, self._options):
            return False
        self._prepared_revision = self._revision
        return True

    def append(self, text: str = "", *, image: RGB | None = None,
               deadline_ns: int | None = None) -> Update:
        """Offer an atomic image/text pair. On backpressure the caller retains the input."""
        return self.offer(text, image, deadline_ns)

    def offer(self, text, image, deadline_ns, *, offered_ns=None, notify=None):
        """The local IPC adapter may also forward the original timestamp and watch progress."""
        if self._closed:
            raise RuntimeError("turn closed")
        if self._pending is not None:
            raise BufferError("unacknowledged update")
        seq = check_update(self._seq, text, image, deadline_ns)
        receipt = Pending(self._revision + 1, seq, deadline_ns=deadline_ns, notify=notify)
        self._input.put_nowait((receipt, text, image))
        self._pending = receipt
        return Update(self.id, receipt.revision, seq, self._account.offer(receipt, offered_ns),
                      lambda: receipt.progress, receipt.wait)

    async def _prompts(self, initial):
        yield 0, initial, None
        while not self._closed:
            receipt, text, image = await self._input.get()
            prompt = await asyncio.to_thread(self._session.backend.template.update, text, image)
            if self._closed:
                return
            self._record.proposal = prompt
            yield receipt.revision, prompt, receipt

    async def _read(self, prompt):
        backend = self._session.backend
        try:
            runner = self._session._stream or backend
            async with aclosing(runner.generate(
                self._prompts(prompt), self.id, self._options
            )) as stream:
                async for part in stream:
                    if self._closed:
                        return
                    now = monotonic_ns()
                    ids = tuple(part.token_ids)
                    reason = part.finish_reason
                    if reason not in (None, "stop", "length"):
                        raise RuntimeError(f"unexpected engine termination {reason!r}")
                    pending = self._pending
                    if part.next_revision is not None:
                        if (reason != "stop" or pending is None or pending.progress.status != "sent"
                                or part.next_revision != pending.revision):
                            raise RuntimeError("unexpected revision marker")
                        # Tokens delivered with this marker still belong to the OLD input.
                        pending.advance(Progress("committed", pending.progress.sent_ns, now))
                        reason = None
                    elif pending and pending.progress.status == "committed" and ids:
                        self._revision = pending.revision
                        if pending.frame_seq is not None:
                            self._seq = pending.frame_seq
                        p = pending.progress
                        pending.advance(Progress("applied", p.sent_ns, p.boundary_ns, now))
                        pending.done.set()
                        self._pending = None
                    self._account.sample(part, self._revision, now)
                    self._record.accept(part)
                    if ids:
                        self._started.set()
                    if ids or reason or part.next_revision is not None:
                        if self._events.qsize() >= self._events.maxsize - 1:
                            raise BufferError("output consumer fell behind")
                        self._events.put_nowait(Delta(
                            self.id, self._revision, self._seq, ids, now, reason,
                            part.edit.kind if part.next_revision is not None else None,
                        ))
                    if reason:
                        self._finish("not_applied")
                        return
                raise RuntimeError("engine stream ended without a terminal event")
        except Exception as exc:
            self._error = exc
        finally:
            self._finish("unconfirmed")

    def _finish(self, status):
        if not self._closed:
            self._closed = True
            self._started.set()
            if self._pending:
                p = self._pending.progress
                if p.boundary_ns is not None:
                    status = "committed_no_output"
                elif status == "cancelled" and p.sent_ns is not None:
                    status = "unconfirmed"
                self._pending.advance(Progress(status, p.sent_ns, p.boundary_ns))
                self._pending.done.set()
            self._events.put_nowait(None)

    async def cancel(self) -> None:
        self._cancelled = True
        while not self._events.empty():
            self._events.get_nowait()
        if not self._closed:
            self._task.cancel()
            self._finish("cancelled")
        else:
            self._events.put_nowait(None)
        await self._join()
        self._settle("error" if self._error else "cancelled")

    async def _join(self):
        try:
            await self._task
        except asyncio.CancelledError:
            if not self._task.cancelled() or asyncio.current_task().cancelling():
                raise

    def __aiter__(self):
        return self

    async def __anext__(self) -> Delta:
        if self._mode == "public":
            raise RuntimeError("turn already has a public reader")
        self._mode = "raw"
        item = await self._next()
        if item.finish:
            self._settle(item.finish)
        return item

    async def events(self):
        """Consumer-side parsing never runs in the engine output pump."""
        if self._mode is not None:
            raise RuntimeError("turn already has a reader")
        self._mode = "public"
        try:
            parser = self._session.backend.parser(self._tools, streams=self._options.streams)
            while not self._cancelled:
                try:
                    item = await self._next()
                except StopAsyncIteration:
                    break
                events = parser.feed(item)
                for event in events:
                    if self._cancelled:
                        return
                    self._account.publish(event)
                    yield event
                if item.finish and not self._cancelled:
                    if self._tools:
                        await asyncio.to_thread(parser.reconcile, self.id, tuple(self._account.published))
                        if self._cancelled:
                            return
                    self._settle(item.finish)
                    yield self._result
                    return
        except Exception:
            self._error = self._error or RuntimeError("public output failed")
            await self.cancel()
            raise

    async def _next(self) -> Delta:
        if self._cancelled or (self._closed and self._events.empty()):
            raise StopAsyncIteration
        event = await self._events.get()
        if self._cancelled:
            raise StopAsyncIteration
        if event is not None:
            return event
        if self._error is not None:
            self._settle("error")
            raise self._error
        raise StopAsyncIteration
