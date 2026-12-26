"""Local synthetic service endpoints. No real microphone, model or desktop."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

from deployment.engine import options
from deployment.profiles import Profiles
from deployment.server import engine_target, speech_policy
from deployment.services import LANListener, local_lease
from deployment.speech_gateway import listener, resolve
from inference.ipc import Resident, connect
from inference.models import Model
from server.speech.asr import SocketRecognizer, SpeechSettings
from server.speech.gateway import Transcriber, stream
from tests.engine.resident_fixture import Fixture
from tests.integration.test_speech_gateway import Endpoint
from tests.server.fakes import SCOPE
from tests.server.test_asr import packet


def fixture(model):
    backend = Fixture(model)
    backend.capabilities = replace(backend.capabilities, interrupt_public_output=True)
    return backend


def service(model, **settings):
    return options(dict(service=settings,
                        model=dict(adapter=model.name, weights="unused", version="fixture")))


class Config(TestCase):
    def test_incomplete_identity_not_repaired(self):
        url = "tls://127.0.0.1:9000"
        for item in ({"ca": ""}, {"certificate": "unused"}, {"key": "unused"}):
            with self.assertRaises(ValueError):
                speech_policy(dict(server={}, asr=dict(url=url, **item)))
            with self.assertRaises(ValueError):
                service(Model.QWEN, url=url, lease="explicit", **item)
        with self.assertRaisesRegex(ValueError, "lease"):
            service(Model.QWEN, url=url)
        with self.assertRaisesRegex(ValueError, "lease"):
            engine_target(dict(url=url, version="fixture", rank=0), Model.QWEN)
        with self.assertRaises(ValueError):
            speech_policy(dict(server={}, asr_en=dict(url=url)))
        with self.assertRaises(ValueError):
            speech_policy(dict(server=dict(asr_en_socket="xin"), asr_en=dict(url=url),
                               asr=dict(socket="other")))

    def test_tls_does_not_use_automatic_local_lease_with_a_second_listener(self):
        with self.assertRaisesRegex(ValueError, "lease"):
            service(Model.QWEN, url="tls://127.0.0.1:9000", socket="unused")

    def test_auto_lease_concurrent_peers_with_synthetic_owner_permissions(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from transport.identity import _write

        # Force four real contenders for one missing lease. On Windows a rename
        # can expose the name before the publishing handle is closed. Finish
        # competing renames before reading. The POSIX test below races freely.
        writers = Barrier(4, timeout=10)
        published = []

        def publish(path, data):
            writers.wait()
            try:
                _write(path, data)
                published.append(data.decode("ascii"))
            finally:
                writers.wait()

        with TemporaryDirectory() as root:
            socket = Path(root) / "a.sock"
            real_stat = Path.stat

            def private(path, **kw):
                entry = real_stat(path, **kw)
                return SimpleNamespace(st_uid=0, st_mode=entry.st_mode & ~0o077, st_size=entry.st_size)

            with patch("deployment.services.os.getuid", return_value=0, create=True), \
                    patch.object(Path, "stat", private):
                with patch("deployment.services._write", publish), ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(local_lease, [socket] * 8))
                self.assertEqual(len(published), 1)
                self.assertEqual(results, published * 8)
                backend = service(Model.QWEN, socket=str(socket))
                target = engine_target(dict(socket=str(socket), version="fixture", rank=1), Model.QWEN)
                self.assertEqual(target.lease, backend["lease"])
                self.assertNotIn(target.lease, repr(target))
                self.assertNotEqual(target.lease, local_lease(socket.with_name("other.sock")))
                socket.with_name("a.sock.lease").write_text("!", encoding="ascii")
                with self.assertRaises(ValueError):
                    local_lease(socket)

    @skipUnless(hasattr(os, "getuid"), "POSIX file permissions")
    def test_private_lease_published_once_and_only_in_protected_directory(self):
        from concurrent.futures import ThreadPoolExecutor
        with TemporaryDirectory() as root:
            socket = Path(root) / "a.sock"
            with ThreadPoolExecutor(max_workers=6) as executor:
                leases = list(executor.map(local_lease, [socket]*12))
            self.assertEqual(len(set(leases)), 1)
            self.assertNotEqual(local_lease(socket.with_name("b.sock")), leases[0])
            entry = socket.with_name("a.sock.lease")
            entry.chmod(0o640)
            with self.assertRaises(ValueError):
                local_lease(socket)
            entry.unlink()
            entry.symlink_to(socket.with_name("b.sock.lease"))
            with self.assertRaises(ValueError):
                local_lease(socket)
            socket.parent.chmod(0o750)
            with self.assertRaises(ValueError):
                local_lease(socket.with_name("c.sock"))


@skipUnless(hasattr(asyncio, "start_unix_server"), "Unix sockets")
class Local(IsolatedAsyncioTestCase):
    async def test_explicit_lease_and_asr_accept_a_shared_socket_directory(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            folder.chmod(0o750)
            path = folder / "engine.sock"
            opts = service(Model.QWEN, socket=str(path), lease="explicit")
            resident = Resident(fixture(Model.QWEN), lease=opts["lease"], version=opts["version"])
            target = engine_target(dict(socket=str(path), lease="explicit", rank=1,
                                        version="fixture"), Model.QWEN)
            async with resident.listen(path), connect(target) as engine:
                self.assertEqual(engine.identity.rank, 1)
            async with listener(folder / "asr.sock", lambda reader, writer: writer.close(), {}):
                self.assertTrue((folder / "asr.sock").is_socket())
            self.assertFalse(list(folder.glob("*.lease")))

    async def test_unix_auto_lease_with_real_ipc(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "test.sock"
            opts = service(Model.QWEN, socket=str(path))
            resident = Resident(fixture(Model.QWEN), lease=opts["lease"], version=opts["version"])
            target = engine_target(dict(url="unix://" + str(path), rank=1, version="fixture"), Model.QWEN)
            async with resident.listen(path), connect(target) as engine:
                self.assertEqual(engine.identity.rank, 1)
                self.assertNotIn(target.lease, repr(target))


@skipUnless(find_spec("cryptography"), "TLS certificate support")
class PrivateNetwork(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("deployment.services.Path.home", return_value=self.root))

    async def test_inference_both_adapters_reuse_pin_and_preserve_rank(self):
        for model in (Model.QWEN, Model.DEEPSEEK):
            backend = fixture(model)
            opts = service(model, url="tls://127.0.0.1:9000", lease="synthetic")
            network = opts["network"]
            network.port = 0
            resident = Resident(backend, lease=opts["lease"], version=opts["version"])
            async with network.listen(resident.accept_network) as server:
                port = server.sockets[0].getsockname()[1]
                target = engine_target(dict(url=f"tls://127.0.0.1:{port}", lease=opts["lease"],
                                            rank=0, version=opts["version"]), model)
                async with connect(target) as engine:
                    self.assertEqual(engine.capabilities.model_id, model.value)
                    await engine.session().prefill([dict(test=0)])
                if backend.ranks > 1:
                    async with connect(replace(target, rank=1)) as other:
                        self.assertEqual(other.identity.rank, 1)
                for bad in (dict(lease="other"), dict(version="wrong"), dict(digest="bad"),
                            dict(rank=backend.ranks)):
                    with self.assertRaises(ValueError):
                        async with connect(replace(target, **bad)):
                            self.fail("invalid identity accepted")
                with self.assertRaises(PermissionError):
                    await replace(target.path, role="asr").open()
            await resident.close()
        self.assertTrue(list(self.root.rglob("pins/*.pem")))
        self.assertFalse(list(self.root.rglob("pins/*.key")))

    async def test_managed_resident_entry_shutdown_and_no_cleartext_requests(self):
        from contextlib import asynccontextmanager, redirect_stdout
        import io
        import json
        from inference.ipc.serve import serve

        opts = service(Model.QWEN, url="tls://127.0.0.1:9000", lease="synthetic")
        network = opts["network"]
        network.port = 0
        listen = network.listen
        stop = asyncio.Event()
        stopped = asyncio.Event()
        backend = fixture(Model.QWEN)
        backend.close = stopped.set

        async def load(*args, **kwargs):
            return backend

        @asynccontextmanager
        async def exercise(accept):
            async with listen(accept) as server:
                port = server.sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    writer.write(b"untrusted")
                    await writer.drain()
                    try:
                        self.assertEqual(await asyncio.wait_for(reader.read(1), 2), b"")
                    except ConnectionResetError:
                        pass
                finally:
                    writer.close()
                target = engine_target(dict(url=f"tls://127.0.0.1:{port}", lease="synthetic",
                                            rank=0, version="fixture"), Model.QWEN)
                async with connect(target) as engine:
                    self.assertEqual(engine.identity.version, "fixture")
                stop.set()
                yield server

        out = io.StringIO()
        with patch.object(network, "listen", exercise), redirect_stdout(out):
            await serve(**opts, stop=stop, loader=load)
        self.assertTrue(stopped.is_set())
        self.assertEqual(json.loads(out.getvalue())["model"], Model.QWEN.value)
        self.assertNotIn(opts["lease"], out.getvalue())

    async def test_speech_language_override_and_replaced_server(self):
        settings = SpeechSettings(silence_ms=40)
        async def accept(reader, writer):
            await stream(reader, writer, Transcriber(Endpoint(), "local"), settings, 2, 3)

        async def pcm():
            for seq, n in enumerate([0, 0, 0, 300, 300, 300, 0, 0], 1):
                yield packet(seq, n)

        async with listener(("127.0.0.1", 0), accept, {}) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"tls://127.0.0.1:{port}"
            policy = speech_policy(dict(server={}, asr=dict(url="unix:///default"), asr_en=dict(url=url)))
            def select(language):
                prefs = SimpleNamespace(asr_language=language, language="zh")
                return Profiles.speech_endpoint(SimpleNamespace(policy=policy),
                                                SimpleNamespace(preferences=prefs))
            self.assertEqual(select("zh"), (str(Path("/default")), None))
            path, connect_speech = select("en")
            self.assertIsNone(path)
            recognizer = SocketRecognizer(SCOPE, connect=connect_speech, settings=settings)
            events = [e async for e in recognizer.recognize(pcm())]
            self.assertEqual([e.text for e in events if e.kind == "final"], ["点击 blue"])
        # Rotate only the listener identity. Keep the original client pin.
        with patch("deployment.services.store", return_value=self.root / "other"):
            changed = LANListener("127.0.0.1", port, "asr", "127.0.0.1")
        async with changed.listen(accept):
            with self.assertRaises(ssl.SSLError):
                await connect_speech()

    async def test_external_service_keeps_lease_and_role_checks(self):
        for model in (Model.QWEN, Model.DEEPSEEK):
            opts = service(model, url="tcp://127.0.0.1:9000", lease="synthetic")
            network = opts["network"]
            network.port = 0
            resident = Resident(fixture(model), lease=opts["lease"], version=opts["version"])
            self.addAsyncCleanup(resident.close)
            async with network.listen(resident.accept_network) as server:
                port = server.sockets[0].getsockname()[1]
                url = f"tcp://127.0.0.1:{port}"
                target = engine_target(dict(url=url, rank=0, lease=opts["lease"], version=opts["version"]), model)
                async with connect(target) as engine:
                    self.assertEqual(engine.capabilities.model_id, model.value)
                    await engine.session().prefill([dict(test=0)])
                for bad in (dict(lease="other"), dict(version="wrong"), dict(model="other")):
                    with self.assertRaises(ValueError):
                        async with connect(replace(target, **bad)):
                            self.fail("invalid deployment")
                with self.assertRaises((ValueError, asyncio.IncompleteReadError, ConnectionError)):
                    await speech_policy(dict(server={}, asr=dict(url=url)))["recognizer"].open()
        self.assertFalse(list(self.root.rglob("*.pem")))
        with self.assertRaisesRegex(ValueError, "lease"):
            service(Model.QWEN, url=url)
        for field in ("ca", "key", "certificate", "server_name"):
            with self.assertRaises(ValueError):
                service(Model.QWEN, url=url, lease="synthetic", **{field: "unused"})
            with self.assertRaises(ValueError):
                speech_policy(dict(server={}, asr=dict(url=url, **{field: "unused"})))

    async def test_external_speech_without_certificates(self):
        settings = SpeechSettings(silence_ms=40)

        async def accept(reader, writer):
            await stream(reader, writer, Transcriber(Endpoint(), "local"), settings, 2, 3)

        async def pcm():
            for seq, n in enumerate([0, 0, 0, 300, 300, 300, 0, 0], 1):
                yield packet(seq, n)

        address = resolve("tcp://127.0.0.1:9500")
        async with listener(replace(address, port=0), accept, {}) as server:
            port = server.sockets[0].getsockname()[1]
            policy = speech_policy(dict(server={}, asr=dict(url=f"tcp://127.0.0.1:{port}")))
            recognizer = SocketRecognizer(SCOPE, connect=policy["recognizer"].open, settings=settings)
            events = [e async for e in recognizer.recognize(pcm())]
            self.assertEqual([e.text for e in events if e.kind == "final"], ["点击 blue"])
        self.assertFalse(list(self.root.rglob("*.pem")))

    async def test_service_endpoints_accept_any_ip(self):
        for host, url in (("0.0.0.0", "tls://0.0.0.0:9040"), ("2001:db8::7", "tls://[2001:db8::7]:9040")):
            settings = service(Model.QWEN, url=url, lease="synthetic")
            self.assertEqual(settings["network"].host, host)
        policy = speech_policy(dict(server={}, asr=dict(url="tls://203.0.113.7:9500")))
        with patch("deployment.services.ServerPin.open") as connect:
            await policy["recognizer"].open()
            connect.assert_awaited_once_with("203.0.113.7", 9500, "203.0.113.7", 8)
