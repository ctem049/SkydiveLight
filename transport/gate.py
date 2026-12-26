"""Serve public certificate discovery and TLS on one port."""
import asyncio
from contextlib import suppress
import socket

from .records import finish
from .endpoints import validate_tls
from .trusted import HELLO as SERVER_HELLO


class Gate:
    """Dispatch once, before TLS. Registration has no path to the desktop handler."""

    @classmethod
    async def bind(cls, host, port, incoming, *, tls_for_peer, registration, timeout, lan=None, limit=65536):
        self = cls()
        self.lan = lan
        self.prefix = SERVER_HELLO[:1]
        self.limit = limit
        self.tasks = set()
        self.pending = set()
        self.closed = False
        self.incoming, self.timeout = incoming, timeout
        self.tls_for_peer, self.registration = tls_for_peer, registration
        # Use asyncio's normal IPv4/IPv6 resolution and bind policy.
        bound = await asyncio.start_server(incoming, host, port, start_serving=False)
        self.sockets = []
        try:
            for original in bound.sockets:
                sock = original.dup()
                self.sockets.append(sock)
                sock.setblocking(False)
                sock.listen(100)
                self._spawn(self._accept(sock))
        except BaseException:
            self.close()
            raise
        finally:
            bound.close()
            await bound.wait_closed()
        return self

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _accept(self, sock):
        loop = asyncio.get_running_loop()
        while not self.closed:
            try:
                conn, _ = await loop.sock_accept(sock)
            except OSError:
                if not self.closed:
                    await asyncio.sleep(.2)
                continue
            if self.closed or len(self.tasks) >= len(self.sockets) + 64:
                conn.close()
                continue
            conn.setblocking(False)
            self.pending.add(conn)
            self._spawn(self._dispatch(conn))

    def _handoff(self, sock):
        # asyncio owns and closes the socket even if the handshake fails.
        self.pending.discard(sock)
        return sock

    async def _dispatch(self, sock):
        writer = None
        try:
            async with asyncio.timeout(self.timeout):
                # Leave ClientHello intact for the selected TLS context.
                while True:
                    try:
                        first = sock.recv(1, socket.MSG_PEEK)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(.01)
                if first == self.prefix and self.registration:
                    reader = asyncio.StreamReader()

                    def connected(_, stream):
                        nonlocal writer
                        writer = stream

                    protocol = asyncio.StreamReaderProtocol(reader, connected)
                    peer, sock = self._handoff(sock), None
                    await asyncio.get_running_loop().connect_accepted_socket(lambda: protocol, peer)
                    await self.registration(reader, writer)
                    return
                if first != b"\x16":
                    return
                loop = asyncio.get_running_loop()
                reader = asyncio.StreamReader(limit=self.limit)
                protocol = asyncio.StreamReaderProtocol(reader, self.incoming)
                context = self.tls_for_peer()
                if self.lan is None:
                    validate_tls(context, False)
                else:
                    self.lan.validate(context)
                peer, sock = self._handoff(sock), None
                await loop.connect_accepted_socket(
                    lambda: protocol, peer, ssl=context,
                    ssl_handshake_timeout=self.timeout, ssl_shutdown_timeout=1)
        except Exception:
            # Invalid public probes and unsuccessful TLS handshakes disclose no policy.
            return
        finally:
            if sock is not None:
                self.pending.discard(sock)
                sock.close()
            if writer is not None:
                with suppress(Exception):
                    await finish(writer)

    def close(self):
        self.closed = True
        for task in tuple(self.tasks):
            task.cancel()
        for sock in self.sockets:
            sock.close()
        for sock in self.pending:
            sock.close()
        self.pending.clear()

    async def wait_closed(self):
        await asyncio.gather(*tuple(self.tasks), return_exceptions=True)
