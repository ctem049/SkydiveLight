"""Isolated WebRTC fixture for protocol and geometry regressions."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import os
from pathlib import Path
import tempfile

from transport import RtcConfig, connect, listen
from tests.rtc.credentials import generate


@asynccontextmanager
async def loopback(offer, *, protocols=()):
    config = RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1")
    async with AsyncExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        out, inc, identity, _ = generate(Path(folder))
        if protocols:
            out.set_alpn_protocols(list(protocols))
            inc.set_alpn_protocols(list(protocols))
        listener = await listen(host="127.0.0.1", port=0, tls=inc, config=config,
                                authorize=lambda cert, item: cert == identity and item == offer)
        stack.push_async_callback(listener.close)
        client = await connect(offer, host="127.0.0.1", port=listener.port, server_hostname="localhost",
                               tls=out, config=config)
        stack.push_async_callback(client.close)
        _, peer = await asyncio.wait_for(listener.accept(), 3)
        stack.push_async_callback(peer.close)
        yield client, peer
