"""Each authenticated stream owns one isolated inference session."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import os
import ssl
from time import monotonic_ns
from pathlib import Path
from secrets import token_hex

from ..api import Delta, Finished, HistoryRef, HistoryUnavailable, SessionOptions
from ..service import LocalEngine
from .frames import Frames, Grid, local_directory
from .identity import Identity, fingerprint, require_identity
from .wire import Channel, failure, write_event


class Stream:
    """Commands and generation run independently, including during public tool output."""

    def __init__(self, link, turn):
        self.link = link
        self.turn = turn
        self.ended = False
        self.pump = self.watch = None

    async def decoded(self):
        accepted = await self.turn.wait_started()
        if not self.ended:
            await self.link.send("decoded", request=self.turn.id, frame=self.turn.frame_seq,
                                 accepted=accepted)

    def progress(self, revision, progress):
        if not self.ended:
            try:
                self.link.write("progress", revision=revision, progress=asdict(progress))
            except ConnectionError:
                self.link.writer.close()

    async def finish(self, *, error=None, last=None):
        if not self.ended:
            self.ended = True
            await self.link.send("end", result=asdict(self.turn.result), error=error, last=last)

    async def forward(self, public):
        stream = self.turn.events() if public else self.turn
        last = None
        try:
            async for event in stream:
                if isinstance(event, Finished):
                    break
                if isinstance(event, Delta) and event.finish:
                    last = asdict(event)
                    break
                write_event(self.link, event)
                await self.link.writer.drain()
        except Exception as exc:
            await self.turn.cancel()
            await self.finish(error=failure(exc))
        else:
            await self.finish(last=last)

    async def abort(self):
        tasks = [task for task in (self.watch, self.pump) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.turn.result is None:
            await self.turn.cancel()

    async def serve(self):
        await self.link.send("started", request=self.turn.id, frame=self.turn.frame_seq,
                             vision_prefetch=self.turn.vision_prefetch)
        try:
            while True:
                packet = await self.link.read(allow_frames=True)
                kind = packet["kind"]
                if packet.get("request") != self.turn.id:
                    raise ConnectionError("wrong request")
                if kind == "release":
                    if not self.ended:
                        raise ConnectionError("turn still active")
                    return monotonic_ns()
                if self.ended:
                    # Late commands belong to this finished request only.
                    continue
                if kind == "cancel":
                    await self.abort()
                    await self.finish()
                elif kind == "watch" and self.watch is None and self.pump is None:
                    self.watch = asyncio.create_task(self.decoded())
                elif kind == "read" and self.pump is None:
                    self.pump = asyncio.create_task(self.forward(packet["public"]))
                elif kind == "append":
                    self.append(packet)
                elif kind == "prepare_image":
                    image, = packet["images"]
                    self.turn.prepare_image(image)
                else:
                    raise ConnectionError("unexpected turn command")
        finally:
            await self.abort()

    def append(self, packet):
        if self.turn.closed:
            self.link.write("late", revision=packet["revision"])
            return
        image, = packet.get("images", (None,))
        update = self.turn.offer(packet["text"], image, packet["deadline_ns"],
                                 offered_ns=packet["offered_ns"], notify=self.progress)
        if update.revision != packet["revision"]:
            raise ConnectionError("wrong revision")


def arguments(op, packet):
    """Decode only declared fields. Text and tool parameters are ordinary JSON values."""
    data = packet["arguments"]
    if "options" in data:
        data["options"] = SessionOptions(**data["options"])
    if op in ("resume", "catch_up", "prepared"):
        try:
            data["history"] = HistoryRef(**data["history"])
        except (KeyError, TypeError) as exc:
            raise HistoryUnavailable("invalid history reference") from exc
    if "images" in packet:
        if op == "resume":
            data["image"], = packet["images"]
        else:
            data["images"] = packet["images"]
    return data


async def prefill(link, operation):
    """An exclusive prefill has no valid inbound commands. EOF must stop its compute."""
    work = asyncio.create_task(operation)
    disconnected = asyncio.create_task(link.reader.read(1))
    try:
        await asyncio.wait((work, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if disconnected.done():
            raise ConnectionError("prefill connection closed or pipelined")
        return work.result()
    finally:
        disconnected.cancel()
        work.cancel()
        await asyncio.gather(disconnected, work, return_exceptions=True)


async def session_loop(link, session):
    while True:
        request = await link.read(allow_frames=True)
        op = request["kind"]
        if op not in ("turn", "resume", "prepared", "prefill", "catch_up"):
            raise ConnectionError("unsupported operation")
        started = False
        try:
            call = getattr(session, op)
            args = arguments(op, request)
            if op in ("prefill", "catch_up"):
                result = await prefill(link, call(**args))
                await link.send("prefilled", result=asdict(result))
            else:
                async with call(**args) as turn:
                    started = True
                    received = await Stream(link, turn).serve()
                await link.send("released", clock=(received, monotonic_ns()))
        except Exception as exc:
            if started or isinstance(exc, ConnectionError):
                raise
            await link.send("error", **failure(exc))


class Resident:
    """A backend outlives any individual Harness connection."""

    def __init__(self, backend, *, lease: str, version: str, defaults=SessionOptions()):
        require_identity(lease, version)
        if not backend.capabilities.model_id:
            raise ValueError("explicit resident identity required")
        self._engines = [LocalEngine(backend, rank=r, defaults=defaults)
                         for r in range(backend.ranks)]
        self._ident = dict(lease=lease, version=version, instance=token_hex(16),
                           capabilities=backend.capabilities, digest=fingerprint(),
                           ranks=backend.ranks, runtime=getattr(backend, "runtime", {}))
        self._connections = set()

    async def accept_network(self, reader, writer):
        await self.accept(reader, writer, network=True)

    async def accept(self, reader, writer, *, network=False):
        self._connections.add(asyncio.current_task())
        link = Channel(reader, writer)
        try:
            async with asyncio.timeout(10):
                hello = await link.expect("hello")
                received = monotonic_ns()
                remote = network or writer.get_extra_info("ssl_object") is not None
                link.network_stream = remote
                target = hello["target"]
                ident = Identity(**self._ident, rank=target["rank"])
                ident.check(**target)
                engine = self._engines[ident.rank]
                session = None if hello["probe"] else engine.session(SessionOptions(**hello["options"]))
                slots = hello.get("slots")
                proof = None
                if slots is not None:
                    if session is None:
                        raise ValueError("probe cannot own frames")
                    address = writer.get_extra_info("sockname")
                    directory = Path(address).parent if isinstance(address, str) else None
                    grid = Grid(**slots["grid"])
                    if remote:
                        try:
                            link.frames = Frames(grid, slots["key"], local_directory(), owner=False)
                            proof = link.frames.challenge()
                            if proof == "00" * 32:
                                link.frames.close()
                                link.frames = None
                                slots = None
                        except OSError:
                            slots = None
                    else:
                        link.frames = Frames(grid, slots["key"], directory, owner=False)
                link.optimize = hello.get("lossless") is True
                await link.send("ready", identity=asdict(ident), defaults=asdict(engine.defaults),
                                slots=slots, proof=proof, lossless=link.optimize,
                                clock=(received, monotonic_ns()))
            if session is not None:
                try:
                    await session_loop(link, session)
                finally:
                    await session.close()
        except ConnectionError:
            pass
        except (KeyError, TypeError, ValueError, OSError, TimeoutError) as exc:
            if not writer.is_closing():
                self._send_error(link, exc)
        finally:
            self._connections.discard(asyncio.current_task())
            await link.close()

    @staticmethod
    def _send_error(link, exc):
        try:
            link.write("error", **failure(exc))
        except ConnectionError:
            pass

    async def close(self):
        active = tuple(self._connections)
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    @asynccontextmanager
    async def listen_tls(self, host, port, context):
        if context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError("inference requires mutual TLS")
        async with await asyncio.start_server(self.accept_network, host, port, ssl=context,
                                               ssl_handshake_timeout=8,
                                               ssl_shutdown_timeout=2) as server:
            try:
                yield server
            finally:
                server.close()
                await self.close()

    @asynccontextmanager
    async def listen(self, path: Path):
        """Bind exclusively. Never replace another process's socket or a stale path."""
        import socket
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("expected an absolute inference socket path")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.bind(str(path))
            inode = path.stat().st_ino
            try:
                sock.setblocking(False)
                server = await asyncio.start_unix_server(self.accept, sock=sock)
                try:
                    yield server
                finally:
                    server.close()
                    await self.close()
                    await server.wait_closed()
            finally:
                if path.is_socket() and path.stat().st_ino == inode:
                    path.unlink()
