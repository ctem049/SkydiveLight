"""Real mTLS loopback, deterministic engine and no real devices."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import ssl
from time import monotonic_ns
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
import zlib

from deployment.addresses import address, endpoint
from deployment.client import destinations
from deployment.server import engine_target, speech_policy
from deployment.profiles import check_limits
from inference.ipc import Grid, Resident, connect
from inference.ipc import pixels
from inference.ipc.network import Clock
from inference.models import Model
from tests.engine.resident_fixture import Fixture
from tests.engine.test_ipc import frame
from tests.rtc.credentials import contexts


class Addresses(TestCase):
    def test_urls_and_inheritance(self):
        self.assertEqual(address("tls://[::1]:9000"), ("::1", 9000))
        self.assertEqual(address("unix:///run/model"), Path("/run/model"))
        self.assertEqual(address("skydivelight://desk", desktop=True), ("desk", 7443))
        client = dict(client=dict(deployment="a"), network=dict(url="tls://b:9", ca="ca"),
                      deployments=dict(a=dict(url="tls://a:999", model="QWEN")))
        self.assertEqual(destinations(client)["a"].network,
                         dict(host="a", server_name="a", port=999, ca="ca"))
        self.assertEqual(speech_policy(dict(server={}, asr=dict(url="unix:///a")))["asr_socket"],
                         str(Path("/a")))

    def test_fail_closed(self):
        for url in ["unix:///tmp/a%00", "unix:///tmp/b%zz", "unix:///tmp/c%2", "tcp://host%23:7",
                    "http://name:1", "tls://user@x:10", "tls://a:0", "tls://a:1/path",
                    "unix://host/a", "tls://a:9000?key=X", "tls://a", "tls://a:9001#",
                    "tls://a:65536", "tls://a:123\n", "unix:relative", "tls://[::1]evil:9"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                address(url)
        with self.assertRaises(ValueError):
            endpoint(dict(socket="one", url="tls://two:80"))
        with self.assertRaises(ValueError):
            engine_target(dict(socket="/run/model", host="other"), Model.QWEN)
        with self.assertRaises(ValueError):
            check_limits(SimpleNamespace(identity=SimpleNamespace(runtime={"context": 131072})),
                         SimpleNamespace(memory=None), SimpleNamespace(context_window=1048576))

    def test_different_epochs(self):
        c = Clock.measured(100, 1023, 1024, 107)
        self.assertEqual((c.offset, c.uncertainty, c.outgoing(200)), (920, 3, 1120))
        packet = dict(result=dict(ended_ns=1200, revisions=[
            dict(offered_ns=1100, progress=dict(applied_ns=1130))], elapsed_ns=13))
        result = c.local(packet)["result"]
        self.assertEqual(result["ended_ns"], 280)
        self.assertEqual(result["elapsed_ns"], 13)
        self.assertEqual(result["revisions"][0]["progress"]["applied_ns"], 210)

    def test_bad_formats_and_bounded_expansion(self):
        for ref in [{"blocks":[1, 0], "length":16384}, {"blocks":[-1], "length":8192},
                    {"blocks":[2, 2], "length":16384}, {"zlib":0}, {"zlib":50000}]:
            with self.assertRaises(ConnectionError):
                pixels.payload_size(ref, 40000)
        for data in [zlib.compress(b"A"*200000), b"invalid", zlib.compress(b"A"*100)+b"x"]:
            with self.assertRaises(ConnectionError):
                pixels.decode({"zlib":len(data)}, data, 100, None)

    def test_sparse_lossless(self):
        old = bytes(65536 * 3)
        new = old[:-3] + b"abc"
        ref, data = pixels.encode(new, old)
        self.assertEqual(pixels.payload_size(ref, len(new)), pixels.BLOCK)
        self.assertEqual(pixels.decode(ref, data, len(new), old), new)


@skipUnless(find_spec("cryptography"), "ephemeral test CA")
class Network(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        _, server, _, base = contexts(self)
        self.base = base
        backend = Fixture(Model.QWEN)
        # Advertise the complete synthetic Harness contract for negotiation.
        backend.capabilities = replace(backend.capabilities, interrupt_public_output=True)
        self.resident = Resident(backend, lease="fixture", version="test1")
        listener = await self.enterAsyncContext(self.resident.listen_tls("127.0.0.1", 0, server))
        port = listener.sockets[0].getsockname()[1]
        self.config = dict(url=f"tls://127.0.0.1:{port}", server_name="localhost",
                           ca=str(base / "ca.pem"), certificate=str(base / "client"),
                           key=str(base / "client"), lease="fixture", version="test1", rank=0)
        self.target = replace(engine_target(self.config, Model.QWEN), grid=Grid(256, 256, 1))

    async def run_turn(self, transfer, *, mapped, compressed):
        async with asyncio.timeout(6), connect(replace(self.target, transfer=transfer)) as engine:
            s = engine.session()
            async with s.turn([dict(test=1)], images=[frame(1)]) as turn:
                edit = turn.append(image=frame(2), deadline_ns=monotonic_ns() + 10**9)
                rows = [item async for item in turn.events()]
                result = rows[-1]
                self.assertEqual((await edit.wait()).status, "applied")
                self.assertEqual(result.revisions[1].offered_ns, edit.offered_ns)
                self.assertEqual(result.revisions[1].progress, await edit.wait())
                self.assertEqual((rows[-2].phase, result.history.frame_seq), ("commit", 2))
            tool = dict(role="tool", tool_call_id=rows[-2].call_id, content="")
            async with s.resume(result.history, "continue", image=frame(3), tool_results=[tool]) as turn:
                history = [ev async for ev in turn.events()][-1].history
                self.assertEqual(history.frame_seq, 3)
            stats = s.transfer_stats
            self.assertEqual(stats["mapped"], mapped)
            self.assertEqual(stats["lossless"], compressed)
            self.assertEqual(s.image_traffic[0], 2 if compressed else 0)
            if mapped:
                self.assertEqual(stats["inline_bytes"], 0)
            elif compressed:
                self.assertLess(stats["inline_bytes"], 2048)
            else:
                self.assertEqual(stats["inline_bytes"], 3 * len(frame(1).pixels))

    async def test_external_transfer_and_resume(self):
        from deployment.services import ExternalService
        async with ExternalService("127.0.0.1", 0, "inference").listen(self.resident.accept_network) as server:
            port = server.sockets[0].getsockname()[1]
            config = dict(url=f"tcp://127.0.0.1:{port}", lease="fixture", version="test1", rank=0)
            self.target = replace(engine_target(config, Model.QWEN), grid=Grid(256, 256, 1))
            await self.run_turn("auto", mapped=True, compressed=True)
            await self.run_turn("lossless", mapped=False, compressed=True)
            await self.run_turn("raw", mapped=False, compressed=False)

    async def test_verified_local_auto(self):
        await self.run_turn("auto", mapped=True, compressed=True)

    async def test_no_mapping_no_replay(self):
        with patch("inference.ipc.client.Frames.create", side_effect=OSError("full")):
            await self.run_turn("auto", mapped=False, compressed=True)
        with patch("inference.ipc.resident.Frames", side_effect=OSError("isolated")):
            await self.run_turn("auto", mapped=False, compressed=True)

    async def test_reduced_mapping_on_small_shared_volume(self):
        import errno
        from inference.ipc.frames import Frames

        create = Frames.create
        attempts = []

        def allocate(grid, directory):
            attempts.append(grid.count)
            if grid.count > 2:
                raise OSError(errno.ENOSPC, "small volume")
            return create(grid, directory)

        with patch.object(Frames, "create", side_effect=allocate):
            async with connect(replace(self.target, grid=Grid(256, 256, 8))) as engine:
                session = engine.session()
                await session.prefill([dict(test=0)], images=[frame(2)])
                self.assertEqual(session.transfer_stats["slots"], 2)
        self.assertEqual(attempts, [8, 4, 2])

    async def test_wrong_proof_refuses_before_any_image(self):
        from inference.ipc.frames import Frames
        original = Frames.challenge

        def spoof(mapping, nonce=None):
            return original(mapping, nonce) if mapping.owner else "12" * 32

        with patch.object(Frames, "challenge", spoof):
            async with connect(self.target) as engine:
                with self.assertRaisesRegex(ConnectionError, "proof"):
                    await engine.session().prefill([dict(test=0)], images=[frame(2)])

    async def test_distinct_ranks_and_disabled_background_on_deployed_interface(self):
        from deployment.resident import open_live
        from tests.integration.test_deployment import ENDPOINT, SETTINGS, GRANT, decode_rgb
        from server.codex.transport import CLI

        for enabled in (False, True):
            settings = SETTINGS if enabled else replace(SETTINGS, memory=None)
            async with open_live(GRANT, settings, ENDPOINT, foreground=self.target,
                                 background=replace(self.target, rank=1), cli=CLI(),
                                 decode=decode_rgb) as live:
                self.assertEqual(live.compaction, "enabled" if enabled else "disabled")
                if enabled:
                    self.assertEqual(live.harness.memory.foreground.identity.rank, 0)
                    self.assertEqual(live.harness.memory.background.identity.rank, 1)

    async def test_frame_change_with_same_sequence_in_another_turn(self):
        from inference.api import RGB
        async with connect(replace(self.target, transfer="lossless")) as engine:
            session = engine.session()
            a = frame(7)
            b = RGB(7, a.width, a.height, a.pixels[:-1] + b"x")
            for image in (a, b, a.resequence(8)):
                result = await session.prefill([dict(test=0)], images=[image])
                self.assertEqual(result.history.frame_seq, image.seq)
            self.assertEqual(session.image_traffic, (1, 2 * len(a.pixels)))
            self.assertLess(session.transfer_stats["inline_bytes"], 11000)

    async def test_force_network_and_raw(self):
        await self.run_turn("lossless", mapped=False, compressed=True)
        await self.run_turn("raw", mapped=False, compressed=False)

    async def test_cross_instance_isolation_and_cancel(self):
        async with connect(self.target) as eng:
            a, b = eng.session(), eng.session()
            async with asyncio.timeout(5), a.turn([dict(test=4)]) as t:
                self.assertTrue(await t.wait_started())
                ref = await b.prefill([dict(test=0)], images=[frame(1)])
                result = await b.catch_up(ref.history, [dict(test=0)], images=[frame(2)])
                self.assertEqual(result.history.frame_seq, 2)
                await t.cancel()
                self.assertEqual(t.result.reason, "cancelled")

    async def test_identity_before_optimization(self):
        for bad in [dict(lease="no"), dict(digest="incorrect"), dict(runtime_digest="bad"),
                    dict(required=("not_supported",))]:
            with self.assertRaises(ValueError):
                async with connect(replace(self.target, **bad)):
                    self.fail("unexpected connection")

    async def test_refuse_unverified_listener(self):
        with self.assertRaises(ValueError):
            async with self.resident.listen_tls("127.0.0.1", 0, ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)):
                self.fail("unverified listener")

    async def test_desktop_url_negotiates_catalog_without_a_grant(self):
        from deployment.client import client_transport
        from transport import Connection, RtcConfig, listen
        from deployment.addresses import tls_context
        from tests.integration.test_combinations import catalog

        async def inspect(cert):
            self.assertTrue(cert)
            return catalog("DEEPSEEK")

        ca, cert = self.base / "ca.pem", self.base / "localhost"
        options = dict(ca=ca, certificate=cert, key=cert)
        from transport.signaling import SINGLE_PROTOCOLS
        server_tls = tls_context(options)
        server_tls.set_alpn_protocols(list(SINGLE_PROTOCOLS))
        listener = await listen(host="127.0.0.1", port=0, tls=server_tls,
                                config=RtcConfig(library="unused"), authorize=lambda *_: False,
                                inspect=inspect)
        self.addAsyncCleanup(listener.close)
        client = self.base / "client"
        config = dict(client={}, rtc=dict(library="unused"),
                      network=dict(ca=ca, certificate=client, key=client,
                                   url=f"skydivelight://127.0.0.1:{listener.port}",
                                   server_name="localhost"))
        channel = Connection(**client_transport(config, destinations(config)[None]))
        self.addAsyncCleanup(channel.close)
        result = await channel.inspect()
        self.assertEqual(result.defaults.model, "DEEPSEEK")

    async def test_tls_speech_from_synthetic_pcm(self):
        from deployment.speech_gateway import listener
        from server.speech.gateway import stream, Transcriber
        from server.speech.asr import SocketRecognizer, SpeechSettings
        from tests.integration.test_speech_gateway import Endpoint
        from tests.server.fakes import SCOPE
        from tests.server.test_asr import packet

        settings = SpeechSettings(silence_ms=40)
        finished = asyncio.Event()

        async def accept(reader, writer):
            try:
                await stream(reader, writer, Transcriber(Endpoint(), "local"), settings, 2, 3)
            finally:
                writer.close()
                finished.set()

        async def samples():
            for i, n in enumerate([0, 0, 0, 300, 300, 300, 0, 0], 1):
                yield packet(i, n)

        cert = self.base / "localhost"
        credentials = dict(ca=self.base / "ca.pem", key=cert, certificate=cert)
        async with listener(("127.0.0.1", 0), accept, credentials) as server:
            port = server.sockets[0].getsockname()[1]
            asr = {k: self.config[k] for k in ("ca", "certificate", "key", "server_name")}
            asr["url"] = f"tls://127.0.0.1:{port}"
            route = speech_policy(dict(server={}, asr=asr))["recognizer"]
            recognizer = SocketRecognizer(SCOPE, connect=route.open, settings=settings)
            events = [event async for event in recognizer.recognize(samples())]
            self.assertEqual([e.text for e in events if e.kind == "final"], ["点击 blue"])
            await asyncio.wait_for(finished.wait(), 2)

    async def test_configured_service_entry(self):
        from contextlib import redirect_stdout
        import io
        import json
        from deployment.engine import options
        from inference.ipc.serve import serve

        config = dict(service=dict(url=self.config["url"], lease="fixture", ca=self.config["ca"],
                                   certificate=self.base / "localhost", key=self.base / "localhost"),
                      model=dict(adapter="deepseek", weights=self.base, version="test1"),
                      engine=dict(tp=4, tuning=dict(gpu_memory_utilization=.8)))
        ready = options(config)
        self.assertEqual(ready["options"]["tp"], 4)
        # Ask the OS for a free ephemeral port in the isolated fixture only.
        ready["network"] = ("127.0.0.1", 0, ready["network"][2])
        closed = asyncio.Event()

        async def load(model, weights, **kwargs):
            backend = Fixture(model)
            backend.close = closed.set
            return backend

        out = io.StringIO()
        stop = asyncio.Event()
        stop.set()
        with redirect_stdout(out):
            await serve(**ready, stop=stop, loader=load)
        self.assertTrue(closed.is_set())
        self.assertEqual(json.loads(out.getvalue())["model"], Model.DEEPSEEK.value)
        self.assertNotIn("fixture", out.getvalue())
