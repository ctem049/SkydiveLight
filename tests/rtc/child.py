"""Isolated loopback client. Arguments are the test port and temporary PKI folder."""

import asyncio
import os
from pathlib import Path
import ssl
import sys

from client.media.av import AvEncoder, BgraFrame
from transport import RtcConfig, connect
from transport.signaling import SINGLE_PROTOCOLS
from shared.events import Receipt
from tests.rtc.test_rtc import FRAME, OFFER, SCOPE, source


async def run():
    folder = Path(sys.argv[2])
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.set_alpn_protocols(list(SINGLE_PROTOCOLS))
    ctx.load_cert_chain(folder / "client")
    ctx.load_verify_locations(cafile=folder / "ca.pem")
    link = await connect(OFFER, host="127.0.0.1", port=int(sys.argv[1]), tls=ctx,
                         server_hostname="localhost",
                         config=RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"],
                                          bind_address="127.0.0.1", timeout=6))
    try:
        encoder = AvEncoder()
        raw = BgraFrame(bytes((20, 60, 210, 255)) * (320*180), (0, 0, 320, 180))
        async for image in encoder.video(source([(FRAME, raw)])):
            await link.send_video(image)
        async for block in encoder.audio(SCOPE, source([(12, bytes(1920))])):
            await link.send_audio(block)
        commands = link.commands()
        message = await asyncio.wait_for(anext(commands), 5)
        if message.basis.frame != FRAME:
            raise AssertionError("incorrect remote frame basis")
        await link.report(Receipt(SCOPE, message.action_id, message.generation, "not_sent", None,
                                  reason="fixture only"))
        await asyncio.wait_for(link.closed.wait(), 4)
    finally:
        await link.close()


if __name__ == "__main__":
    asyncio.run(run())
