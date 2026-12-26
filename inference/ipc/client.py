"""One bound Engine per explicit target, with a private connection per session."""

import asyncio
import os
from time import monotonic_ns
from contextlib import asynccontextmanager
from dataclasses import asdict
from errno import ENOSPC
from weakref import WeakSet, finalize

from ..api import Capabilities, HistoryRef, HistoryUnavailable, Sampling, SessionOptions
from .frames import Frames, local_directory
from .network import NetworkAddress, Clock
from .generation import RemoteTurn
from .identity import Identity, Target
from .wire import Channel, unpack_result


async def allocate_frames(grid, directory):
    """Allocation for a new background session must not block live event delivery."""
    pending = asyncio.get_running_loop().run_in_executor(None, Frames.create, grid, directory)

    def release_late(done):
        if not done.cancelled() and done.exception() is None:
            done.result().close()

    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        pending.add_done_callback(release_late)
        raise


async def _slots(link, target, remote):
    if not target.grid or target.transfer in ("raw", "lossless"):
        return None
    if remote:
        # A matching address is a hint only. Namespaces and container mounts
        # can differ even on loopback. Require a random shared-memory proof.
        if link.writer.get_extra_info("sockname")[0] != link.writer.get_extra_info("peername")[0]:
            return None
    try:
        directory = local_directory() if remote else target.path.parent
        grid = target.grid
        while True:
            try:
                link.frames = await allocate_frames(grid, directory)
                break
            except OSError as exc:
                if exc.errno != ENOSPC or grid.count == 1:
                    raise
                grid = type(grid)(grid.width, grid.height, grid.count // 2)
    except (OSError, MemoryError):
        return None
    if remote:
        link.frames.challenge(os.urandom(32))
    return dict(key=link.frames.key, grid=asdict(link.frames.grid))


async def _open(target, dial, *, instance=None, options=SessionOptions()):
    async with asyncio.timeout(10):
        remote = isinstance(target.path, NetworkAddress)
        streams = await target.path.open() if remote else await dial(target.path)
        link = Channel(*streams)
        link.network_stream = remote
        try:
            if remote and target.path.tls_required and not link.writer.get_extra_info("ssl_object"):
                raise ConnectionError("TLS required for network inference")
            fields = target.request(instance)
            slots = await _slots(link, target, remote) if instance is not None else None
            optimize = target.transfer in ("auto", "lossless")
            sent = monotonic_ns()
            await link.send("hello", target=fields, options=asdict(options), probe=instance is None,
                            slots=slots, lossless=optimize)
            response = await link.expect("ready")
            if remote:
                link.clock = Clock.measured(sent, *response["clock"], monotonic_ns())
                if link.frames and response.get("slots") is None:
                    link.frames.close()
                    link.frames = slots = None
                if link.frames and response.get("proof") != link.frames.challenge():
                    raise ConnectionError("resident mapping proof failed")
            link.optimize = optimize and response.get("lossless") is True
            if response.get("slots") != slots:
                raise ConnectionError("resident slot layout mismatch")
            if link.frames:
                link.frames.unlink()
            data = response["identity"]
            data["capabilities"] = Capabilities(**data["capabilities"])
            identity = Identity(**data)
            identity.check(**fields)
            return link, identity, Sampling(**response["defaults"])
        except BaseException:
            await link.close()
            raise


class RemoteEngine:
    def __init__(self, target, dial, identity, defaults):
        self._target = target
        self._dial = dial
        self.identity = identity
        self.defaults = defaults
        self._sessions = WeakSet()
        self._closed = False

    @property
    def capabilities(self):
        return self.identity.capabilities

    def session(self, options=SessionOptions()):
        if self._closed:
            raise RuntimeError("engine handle closed")
        session = RemoteSession(self, options)
        self._sessions.add(session)
        return session

    async def attach(self, options):
        if self._closed:
            raise RuntimeError("engine handle closed")
        link, identity, defaults = await _open(
            self._target, self._dial, instance=self.identity.instance, options=options,
        )
        if self._closed or identity != self.identity or defaults != self.defaults:
            await link.close()
            raise ConnectionError("resident changed during attachment")
        return link

    async def close(self):
        self._closed = True
        await asyncio.gather(*(s.close() for s in list(self._sessions)))


@asynccontextmanager
async def connect(target: Target, *, _dial=None):
    """Verify the deployment before returning an Engine. No fallback or background scan."""
    dial = _dial or getattr(asyncio, "open_unix_connection", None)
    if not dial and not isinstance(target.path, NetworkAddress):
        raise ValueError("Unix sockets unavailable, use a network endpoint")
    probe, identity, defaults = await _open(target, dial)
    await probe.close()
    engine = RemoteEngine(target, dial, identity, defaults)
    try:
        yield engine
    finally:
        await engine.close()


class RemoteSession:
    def __init__(self, engine, options):
        self._engine = engine
        self._options = options
        self._base = options.apply(engine.defaults, supports_reset=engine.capabilities.reset_on_frame)
        self._link = None
        self._cleanup = None
        self._busy = self._closed = False

    @property
    def sampling(self):
        return self._base.effective()

    @property
    def image_traffic(self):
        """Cumulative references reused and bytes published across this lease."""
        return (self._link.reused_images, self._link.rgb_bytes) if self._link else (0, 0)

    @property
    def transfer_stats(self):
        link = self._link
        if not link:
            return None
        return dict(mapped=link.frames is not None, slots=link.frames.grid.count if link.frames else 0,
                    lossless=link.optimize,
                    inline_bytes=link.wire_bytes, clock_uncertainty_ns=link.clock.uncertainty)

    @property
    def frame_counts(self):
        """Number of shared and inline images issued on this particular session."""
        return (self._link.shared_images, self._link.inline_images) if self._link else (0, 0)

    async def close(self):
        self._closed = True
        if self._link is not None:
            self._cleanup.detach()
            await self._link.close()

    @asynccontextmanager
    async def _operation(self, op, *, images=(), **arguments):
        if self._closed:
            raise ConnectionError("session closed")
        if self._busy:
            raise RuntimeError("concurrent turns require separate sessions")
        if "history" in arguments:
            ref = arguments["history"]
            if not isinstance(ref, HistoryRef):
                raise HistoryUnavailable("invalid history reference")
            arguments["history"] = asdict(ref)
        if "options" in arguments:
            arguments["options"] = asdict(arguments["options"])
        self._busy = True
        try:
            if self._link is None:
                self._link = await self._engine.attach(self._options)
                self._cleanup = finalize(self, self._link.shutdown)
                if self._closed:
                    raise ConnectionError("session closed during attachment")
            await self._link.send(op, arguments=arguments, images=images)
            yield self._link
        except (asyncio.CancelledError, ConnectionError):
            await self.close()
            raise
        finally:
            self._busy = False

    @asynccontextmanager
    async def _stream(self, op, *, options=None, **kwargs):
        options = options or SessionOptions()
        sample = options.apply(self._base, supports_reset=self._engine.capabilities.reset_on_frame)
        async with self._operation(op, options=options, **kwargs) as link:
            started = await link.expect("started")
            turn = RemoteTurn(link, started, sample.effective())
            try:
                yield turn
            finally:
                await turn.release()

    def turn(self, messages, *, images=(), tools=None, options=None):
        return self._stream("turn", messages=messages, images=images, tools=tools, options=options)

    def resume(self, history, text="", *, image=None, tool_results=(), options=None):
        return self._stream("resume", history=history, text=text, tool_results=tool_results,
                            images=(image,) if image is not None else (), options=options)

    def prepared(self, history, *, options=None):
        return self._stream("prepared", history=history, options=options)

    async def _prime(self, op, **kwargs):
        async with self._operation(op, **kwargs) as link:
            response = await link.expect("prefilled")
            result = unpack_result(response["result"])
            return result

    async def prefill(self, messages, *, images=(), tools=None):
        return await self._prime("prefill", messages=messages, images=images, tools=tools)

    async def catch_up(self, history, messages, *, images=()):
        return await self._prime("catch_up", history=history, messages=messages, images=images)
