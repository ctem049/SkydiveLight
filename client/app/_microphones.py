"""One native enumeration at a time. A scan never grants or opens a device."""
import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from threading import Thread
from time import monotonic
from typing import Callable

from client.session.options import selected_microphone

DISCOVERY_TIMEOUT = 5.


@dataclass(frozen=True)
class DirectMicrophone:
    """Direct panels have no catalog. Bind each displayed name to its exact launch device."""
    read: Callable
    key: str
    start: Callable

    def bind(self, devices):
        mic = selected_microphone(devices, self.key)
        return mic.name if mic else None, partial(self.start, microphone=mic)


async def confirm_devices(read, wait=None):
    """Stop waiting on native enumeration without granting late results any authority."""
    job = enumerate_async(read)
    try:
        async with asyncio.timeout(DISCOVERY_TIMEOUT):
            return await (wait(job) if wait else asyncio.wrap_future(job))
    except TimeoutError as exc:
        raise TimeoutError("microphone discovery timed out") from exc


def enumerate_async(read):
    """A stuck native query must not keep the GUI or asyncio's executor alive."""
    result = Future()

    def run():
        if not result.set_running_or_notify_cancel():
            return
        try:
            result.set_result(tuple(read()))
        except Exception as exc:
            result.set_exception(exc)

    try:
        Thread(target=run, daemon=True, name="MicrophoneDiscovery").start()
    except RuntimeError as exc:
        result.set_exception(exc)
    return result


class DeviceRefresh:
    """Poll on the UI thread. Coalesce page changes without reusing a stale list."""

    def __init__(self, read, *, timeout=DISCOVERY_TIMEOUT):
        self.read = read
        self.timeout = timeout
        self._job = None
        self._stale = False
        self.pending = False

    def request(self):
        if self.read is None:
            return
        self.pending = True
        self._deadline = monotonic() + self.timeout
        self._stale = self._job is not None and not self._job.done()
        if not self._stale:
            self._job = enumerate_async(self.read)

    def cancel(self):
        self.pending = False
        if self._job is not None:
            self._job.cancel()

    def poll(self):
        if not self.pending:
            return None
        if monotonic() >= self._deadline:
            # Keep the driver slot occupied, but let the user review a video-only grant.
            self.cancel()
            return ()
        if not self._job.done():
            return None
        job, self._job = self._job, None
        if self._stale:
            self._stale = False
            self._job = enumerate_async(self.read)
            return None
        self.pending = False
        try:
            return job.result()
        except Exception:
            return ()  # No endpoint can be confirmed. Do not expose native diagnostics.
