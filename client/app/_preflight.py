"""At most one current readiness check. Only the UI decides whether to use its result."""
import asyncio
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from shared.protocol.failures import error_tag
from shared.protocol.desktop import DesktopCatalog


@dataclass(frozen=True, slots=True)
class Reply:
    catalog: DesktopCatalog | None
    failure: str | None
    checked: float


class _Attempt:
    """A retired attempt has no way to publish to the next route's mailbox."""

    def __init__(self):
        self.result = SimpleQueue()
        self.cancelled = Event()
        self.task = None

    async def run(self, inspect):
        self.task = asyncio.current_task()
        try:
            if not self.cancelled.is_set():
                self.result.put(Reply(await inspect(), None, monotonic()))
        except (Exception, asyncio.CancelledError) as exc:
            self.result.put(Reply(None, error_tag(exc), monotonic()))
        finally:
            self.task = None

    def cancel(self):
        self.cancelled.set()
        task = self.task
        if task is not None:
            try:
                task.get_loop().call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # The worker already closed.


class Preflight:
    """Same-route refresh drains one check. Switching routes detaches it immediately."""

    ttl = 5.

    def __init__(self, loop):
        self.loop = loop
        self._active = None
        self._discard = False
        self._retry = 1.
        self._next = 0.

    @property
    def pending(self):
        return self._active is not None

    @property
    def fresh(self):
        return not self.pending and monotonic() < self._next

    def accepted(self):
        self._retry = 1.
        self._next = monotonic() + self.ttl

    def refresh(self):
        self._discard = self.pending
        self._next = 0.

    def cancel(self):
        active, self._active = self._active, None
        self._retry = 1.
        self.refresh()
        if active is not None:
            active.cancel()

    def _start(self, inspect):
        self._active = attempt = _Attempt()
        job = attempt.run(inspect)
        try:
            if self.loop is not None:
                asyncio.run_coroutine_threadsafe(job, self.loop)
            else:
                Thread(target=asyncio.run, args=(job,), name="desktop-readiness", daemon=True).start()
        except RuntimeError as exc:
            job.close()
            attempt.result.put(Reply(None, error_tag(exc), monotonic()))

    def poll(self, inspect):
        if not self.pending:
            if inspect is None or monotonic() < self._next:
                return None
            self._start(inspect)
        try:
            reply = self._active.result.get_nowait()
        except Empty:
            return None
        self._active = None
        if self._discard:
            self._discard = False
            return None
        now = monotonic()
        if reply.catalog is None:
            self._next = now + self._retry
            self._retry = min(30., self._retry * 2)
        elif now >= reply.checked + self.ttl:
            self._next = 0.
            return Reply(None, "StaleCheck", reply.checked)
        else:
            self._retry = 1.
            self._next = reply.checked + self.ttl
        return reply

    def rejected_locally(self):
        self._next = monotonic() + 2.
