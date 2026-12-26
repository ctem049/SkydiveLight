"""Client side of one streaming turn. A single pump owns the session reader."""

import asyncio
from dataclasses import replace
from time import monotonic_ns

from ..api import Delta, Finished, Progress, Revision, ToolFragment, Update
from ..api.requests import RGB, check_update
from ..runtime.backend import Pending
from .wire import remote_error, unpack_event, unpack_result
from .network import Clock


class RemoteTurn:
    def __init__(self, link, started, sampling):
        self.id = started["request"]
        self._link = link
        self._seq = started["frame"]
        self._sampling = sampling
        self._mode = self._result = self._error = self._pending = None
        self._cancelled = self._late = False
        self._initial = Revision(0, self._seq, monotonic_ns(), Progress("unconfirmed"), 0, None)
        self._updates = []
        self._prefetch = started.get("vision_prefetch") is True
        self._prepared_revision = None
        self._started = None
        self._consumed = False
        self._queue = asyncio.Queue(maxsize=256)
        self._calls = {}
        self._task = asyncio.create_task(self._read())

    @property
    def closed(self):
        return self._result is not None or self._late or self._cancelled

    @property
    def result(self):
        return self._result

    async def wait_started(self):
        if self._mode is not None or self._updates:
            raise RuntimeError("startup evidence must precede read or append")
        if self.closed:
            return False
        if self._started is None:
            self._started = asyncio.get_running_loop().create_future()
            self._link.write("watch", request=self.id)
        return await asyncio.shield(self._started)

    def prepare_image(self, image):
        if (not self._prefetch or self.closed or self._pending
                or self._prepared_revision == len(self._updates)):
            return False
        if not isinstance(image, RGB) or self._seq is not None and image.seq <= self._seq:
            return False
        if not self._link.prepare_image(self.id, image):
            return False
        self._prepared_revision = len(self._updates)
        return True

    def append(self, text="", *, image=None, deadline_ns=None):
        if self.closed:
            raise RuntimeError("turn closed")
        if self._pending:
            raise BufferError("unacknowledged update")
        seq = check_update(self._seq, text, image, deadline_ns)
        p = Pending(len(self._updates) + 1, seq)
        offered = monotonic_ns()
        self._link.write("append", request=self.id, revision=p.revision, text=text,
                         offered_ns=self._link.clock.outgoing(offered),
                         deadline_ns=self._link.clock.outgoing(deadline_ns),
                         images=(image,) if image is not None else ())
        self._pending = p
        self._updates.append((p, offered))
        return Update(self.id, p.revision, seq, offered, lambda: p.progress, p.wait)

    def _progress(self, revision, progress):
        pending = self._pending
        if pending is None or revision != pending.revision:
            raise ConnectionError("unexpected input acknowledgement")
        pending.progress = progress
        if progress.status not in ("sent", "committed"):
            if progress.status == "applied":
                self._seq = pending.frame_seq
            self._pending = None
            pending.done.set()

    def _settle(self, result):
        if result.request_id != self.id:
            raise ConnectionError("unexpected turn result")
        # A locally accepted offer may have crossed an already emitted terminal message.
        if self._pending:
            revision = self._pending.revision
            progress = (result.revisions[revision].progress if revision < len(result.revisions)
                        else Progress("not_applied"))
            self._progress(revision, progress)
        for p, offered in self._updates[len(result.revisions) - 1:]:
            extra = Revision(p.revision, p.frame_seq, offered, p.progress, 0, None)
            result = replace(result, revisions=result.revisions + (extra,))
        self._result = result

    def _lost(self, exc):
        self._error = exc
        self._link.writer.close()
        if self._pending:
            pending = self._pending
            self._progress(pending.revision, replace(pending.progress, status="unconfirmed"))
        # Report only received evidence. No synthetic history or automatic replay on loss.
        rows = tuple(Revision(p.revision, p.frame_seq, when, p.progress, 0, None)
                     for p, when in self._updates)
        self._result = Finished(
            self.id, "error", (self._initial, *rows),
            tuple(k for k, v in self._calls.items() if v == "commit"),
            tuple(k for k, v in self._calls.items() if v != "commit"),
            None, None, None, monotonic_ns(), self._sampling, None,
        )
        self._clear()

    def _push(self, event):
        if event.request_id != self.id:
            raise ConnectionError("unexpected output request")
        if self._cancelled:
            return
        if self._queue.qsize() >= self._queue.maxsize - 1:
            raise BufferError("output consumer fell behind")
        self._queue.put_nowait(event)

    async def _read(self):
        try:
            while True:
                packet = self._link.clock.local(await self._link.read())
                kind = packet["kind"]
                if kind == "event":
                    self._push(unpack_event(packet))
                elif kind == "decoded":
                    if (self._started is None or self._started.done()
                            or packet["request"] != self.id or packet["frame"] != self._initial.frame_seq
                            or type(packet["accepted"]) is not bool):
                        raise ConnectionError("invalid startup acknowledgement")
                    self._started.set_result(packet["accepted"])
                elif kind == "progress":
                    self._progress(packet["revision"], Progress(**packet["progress"]))
                elif kind == "late":
                    self._late = True
                    self._progress(packet["revision"], Progress("not_applied"))
                elif kind == "end":
                    self._settle(unpack_result(packet["result"]))
                    if packet["error"]:
                        self._error = remote_error(packet["error"])
                    elif self._mode == "public":
                        self._push(self._result)
                    elif packet["last"]:
                        self._push(unpack_event(dict(tag="Delta", event=packet["last"])))
                    return
                else:
                    raise ConnectionError("unexpected stream response")
        except Exception as exc:
            self._lost(exc)
        finally:
            if self._started is not None and not self._started.done():
                self._started.set_result(False)
            self._queue.put_nowait(None)

    def _start(self, mode):
        if self._mode is not None:
            raise RuntimeError("turn already has a reader")
        self._mode = mode
        if not self._cancelled and self._result is None:
            self._link.write("read", request=self.id, public=mode == "public")

    async def _next(self):
        if self._cancelled or (self._task.done() and self._queue.empty()):
            raise StopAsyncIteration
        event = await self._queue.get()
        if self._cancelled:
            raise StopAsyncIteration
        if event is None:
            if self._error:
                raise self._error
            raise StopAsyncIteration
        if isinstance(event, ToolFragment):
            self._calls[event.call_id] = event.phase
        if isinstance(event, Finished) or (isinstance(event, Delta) and event.finish):
            self._consumed = True
        return event

    async def events(self):
        self._start("public")
        while True:
            try:
                event = await self._next()
            except StopAsyncIteration:
                return
            yield event
            if isinstance(event, Finished):
                return

    def __aiter__(self):
        return self

    async def __anext__(self) -> Delta:
        if self._mode is None:
            self._start("raw")
        elif self._mode != "raw":
            raise RuntimeError("turn already has a public reader")
        return await self._next()

    def _clear(self):
        while not self._queue.empty():
            self._queue.get_nowait()

    async def cancel(self):
        if not self._cancelled:
            self._cancelled = True
            self._clear()
            if self._task.done():
                self._queue.put_nowait(None)
            if self._result is None and not self._link.writer.is_closing():
                self._link.write("cancel", request=self.id)
        await asyncio.shield(self._task)
        if not self._consumed and self._result.reason != "error":
            self._result = replace(
                self._result, reason="cancelled", history=None,
                committed_calls=tuple(k for k, v in self._calls.items() if v == "commit"),
                interrupted_calls=tuple(k for k, v in self._calls.items() if v != "commit"),
            )

    async def release(self):
        if not self._consumed:
            await self.cancel()
        if not self._link.writer.is_closing():
            sent = monotonic_ns()
            await self._link.send("release", request=self.id)
            reply = await self._link.expect("released")
            if self._link.network_stream:
                # Use the existing exchange between turns. Never move the clock
                # while an observation or any of its receipts are still active.
                sample = Clock.measured(sent, *reply["clock"], monotonic_ns())
                if sample.uncertainty <= self._link.clock.uncertainty + 1_000_000:
                    self._link.clock = sample
