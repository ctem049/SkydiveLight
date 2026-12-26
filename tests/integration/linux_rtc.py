"""Local-only mutual TLS and RTC fixture shared by the fake and native X11 desktops."""
import asyncio
from contextlib import asynccontextmanager
import os

from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences


@asynccontextmanager
async def connected(case, config, owner, grant, choice, backend):
    from deployment.client import launch_headless
    from server.media.av import Receiver
    from server.observation.display import Display
    from tests.rtc.credentials import contexts
    from transport import RtcConfig, listen
    from transport.signaling import TASK_ALPN

    _, server, identity, directory = contexts(case)
    server.set_alpn_protocols([TASK_ALPN])
    rtc = dict(library=os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1", timeout=6)

    async def inspect(cert):
        case.assertEqual(cert, identity)
        return DesktopCatalog(
            Preferences("QWEN", "en", 1., True, "fixed", 128), ("thinking",), 256,
            True, True, False, DesktopSupport(("linux",), ("short_js",)))

    def authorize(cert, offer):
        return cert == identity and offer.grant == grant and offer.device_profile == choice.profile

    server = await listen(host="127.0.0.1", port=0, tls=server, config=RtcConfig(**rtc),
                          authorize=authorize, inspect=inspect)
    case.addAsyncCleanup(server.close)
    config = dict(config, rtc=rtc, network=dict(
        host="127.0.0.1", port=server.port, server_name="localhost",
        ca=directory / "ca.pem", certificate=directory / "client", key=directory / "client"))
    task = asyncio.create_task(launch_headless(config, grant, backend, selection=choice))
    try:
        async with asyncio.timeout(10):
            accept = asyncio.create_task(server.accept())
            try:
                done, _ = await asyncio.wait((accept, task), return_when=asyncio.FIRST_COMPLETED)
                if task in done:
                    await task
                    case.fail("client exited before accept")
                offer, link = await accept
            finally:
                if not accept.done():
                    accept.cancel()
                    await asyncio.gather(accept, return_exceptions=True)
            case.addAsyncCleanup(link.close)
            pair = link.selected_pair()
            case.assertEqual(len(pair), 2)
            case.assertTrue(all("127.0.0.1" in s and "UDP" in s for s in pair))
            receiver = Receiver(offer.grant, link, Display(offer.monitors, "fixed"),
                                transport=offer.transport)
            yield link, receiver
            owner.revoke()
            await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
