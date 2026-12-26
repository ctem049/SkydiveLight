"""A bounded worker mailbox with at most one scheduled wake-up."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from threading import Event, Lock, Thread


class StopSignal(Event):
    def __init__(self):
        super().__init__()
        self._guard = Lock()
        self._notify = None

    @contextmanager
    def interrupt(self, notify):
        with self._guard:
            self._notify = notify
        try:
            yield
        finally:
            with self._guard:
                self._notify = None

    def set(self):
        super().set()
        with self._guard:
            if self._notify:
                self._notify()


class Channel:
    def __init__(self, name, capacity, source):
        self.source = source
        self.signal = StopSignal()
        self.worker = Thread(target=self._run, name=f"capture-{name}", daemon=True)
        self.loop = asyncio.get_running_loop()
        self.ready = asyncio.Event()
        self.lock = Lock()
        self.pending = deque(maxlen=capacity)
        self.waiting = self.done = False
        self.dropped = 0
        self.error = None

    def _wake(self):
        if self.waiting and not self.loop.is_closed():
            self.waiting = False
            self.loop.call_soon_threadsafe(self.ready.set)

    def _push(self, item):
        with self.lock:
            if self.signal.is_set():
                return
            if len(self.pending) == self.pending.maxlen:
                self.dropped += 1
            self.pending.append(item)
            self._wake()

    def _run(self):
        try:
            if not self.signal.is_set():
                self.source(self.signal, self._push)
        except BaseException as error:
            self.error = error
        finally:
            self.source = None
            with self.lock:
                self.done = True
                self._wake()

    def stop(self):
        self.signal.set()
        with self.lock:
            self.pending.clear()
            self._wake()

    async def read(self):
        while True:
            with self.lock:
                if self.signal.is_set():
                    return None
                if self.error is not None:
                    raise self.error
                if self.pending:
                    return self.pending.popleft()
                if self.done:
                    return None
                self.ready.clear()
                self.waiting = True
            await self.ready.wait()
