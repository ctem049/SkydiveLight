"""Typed desktop addresses and model selection, with no user credentials or devices."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from client.app.macos.choices import Choices, DIRECT
from client.app.macos.session import MacController, MacSessionView
from client.platform.macos.geometry import Target
from deployment.config import configure_access
from deployment.server import desktop_listener
from deployment.examples.macos_demo import LocalStop, Recorder
from deployment.macos import skydivelight
from deployment.macos.connection import ConnectionManager
from shared.protocol.failures import HandshakeRejected, Rejection
from tests.macos.test_session import CATALOG, LIBRARY, PREFS, SyntheticCapture, begin, config
from transport import listen


class Startup(unittest.TestCase):
    def test_only_missing_default_opens_direct_entry(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / ".skydivelight" / "client.toml"
        with patch.object(Path, "home", return_value=root), patch.object(skydivelight, "launch") as launch:
            skydivelight.main()
            launch.assert_called_once_with(None)
            path.parent.mkdir()
            for data in ('[client', 'models = []', 'deployments = []', 'rtc = "bad"', '[deployments]\nlab = 1'):
                with self.subTest(data=data):
                    path.write_text(data)
                    launch.reset_mock()
                    skydivelight.main()
                    launch.assert_called_once_with(None, path)
                    with self.assertRaises(ValueError):
                        skydivelight.read_config(path)

    def test_direct_start_requires_current_profile_and_valid_address(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        choices = Choices(folder / "choices.json")
        choices.data = dict(path=None, digest="unknown", address="other:7443", profiles={})
        self.assertFalse(choices.direct)
        self.assertFalse(choices.matches(None, True))
        self.assertEqual(ConnectionManager.direct(folder).config["access"]["mode"], "external")
        manager = ConnectionManager.direct(folder, trusted=True)
        self.assertEqual(manager.config["access"]["mode"], "trusted")
        self.assertFalse(manager.config["_trusted"][None].exists())
        with self.assertRaises(ValueError):
            choices.save(None, DIRECT, None, "short_js", address="")
        choices.save(None, DIRECT, None, "short_js", address="new:7443")
        self.assertTrue(Choices(choices.path).matches(None, True))

    def test_direct_and_example_scale_4k_displays(self):
        from client.media.av import SessionEncoder
        from shared.events import Grant, Scope
        example = Path(__file__).resolve().parents[2] / "deployment/examples/macos-client.toml"
        direct = ConnectionManager.direct(Path(self.enterContext(TemporaryDirectory())))
        for manager, expected in ((direct, (1280, 736)),
                                  (ConnectionManager(skydivelight.read_config(example)), (1280, 736)),
                                  (ConnectionManager(config(transport="source")), (3840, 2160))):
            offer = Mock(transport=manager.local.transport, monitors=((0, 0, 3840, 2160),),
                         preferences=replace(PREFS, scale="1/3"),
                         grant=Grant(Scope("test", 1), True, False, False, False))
            encoder, _ = SessionEncoder.for_offer(manager.encoder, offer)
            self.assertEqual(encoder.encoded_size(3840, 2160), expected)


class Locations(unittest.IsolatedAsyncioTestCase):
    async def test_address_formats_and_model_pins(self):
        manager = ConnectionManager(config(expected_model="QWEN"))
        self.assertEqual(manager.location(None, " GPU.example ").authority, "gpu.example:7443")
        self.assertEqual(manager.location(None, "[::1]:8443").url, "skydivelight://[::1]:8443")
        for invalid in ("", "https://host", "user@host", "host:70000", "host:0", "host/path", "host?token"):
            with self.assertRaises(ValueError):
                manager.location(None, invalid)
        with self.assertRaises(PermissionError):
            await manager.inspect(None, "short_js", model="DEEPSEEK")
        named = ConnectionManager(dict(config(deployment="lab"),
                                       deployments={"lab": dict(model="DEEPSEEK", url="gpu.example:1234")}))
        self.assertEqual(named.location("lab", "").authority, "gpu.example:1234")
        with self.assertRaises(PermissionError):
            await named.inspect("lab", "short_js", location=manager.location(None, "other.example"))

    async def test_direct_settings_are_scoped_by_endpoint_and_model(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        file = root / "choices.json"
        choices = Choices(file)
        args = None, DIRECT, None, "short_js"
        choices.save(*args, PREFS, address="first:7443", target="display")
        choices.save(*args, address="second:7443", requested_model="DEEPSEEK")
        restored = Choices(file)
        self.assertTrue(restored.direct)
        self.assertEqual(restored.data["requested_model"], "DEEPSEEK")
        self.assertFalse(restored.profile(None, "short_js", "QWEN", address="second:7443"))
        self.assertFalse(restored.profile(None, "short_js", "DEEPSEEK", address="first:7443"))
        self.assertEqual(restored.profile(None, "short_js", "QWEN", address="first:7443")["target"], "display")
        restored.forget()
        self.assertFalse(Choices(file).direct)


@unittest.skipUnless(find_spec("cryptography") and find_spec("av"), "local TLS and synthetic encoder")
class Directory(unittest.IsolatedAsyncioTestCase):
    async def setup_directory(self, *, pin=False):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.manager = ConnectionManager.direct(self.root, trusted=pin)
        self.addAsyncCleanup(self.manager.close)
        self.observed = []
        self.offline = set()
        rtc = dict(library=LIBRARY or "unused", bind_address="127.0.0.1", timeout=5)
        self.manager.config["rtc"] = rtc
        server = dict(network=dict(url="127.0.0.1:7443"), rtc=rtc, models={"DEEPSEEK": {}}, server={})
        if pin:
            server["access"] = {"mode": "trusted"}
        configure_access(server, self.root / "server.toml")
        self.access, self.options = desktop_listener(server, server["server"])
        self.options["port"] = 0
        self.location = await self.listener()

    async def listener(self):
        def callbacks(name):
            async def probe(cert):
                self.assertIn(cert, self.access)
                self.observed.append(name)
                if name in self.offline:
                    raise HandshakeRejected(Rejection.UNAVAILABLE)
                return replace(CATALOG, defaults=replace(PREFS, model=name))
            return probe, lambda cert, offer: cert in self.access and offer.preferences.model == name

        routes = {model: callbacks(model) for model in ("QWEN", "DEEPSEEK")}
        probe, authorize = routes["QWEN"]
        self.server = await listen(**self.options, inspect=probe, authorize=authorize,
                                   routes=routes, permitted=self.access)
        self.addAsyncCleanup(self.server.close)
        return self.manager.location(None, f"127.0.0.1:{self.server.port}")

    async def probe(self, model=None):
        return await self.manager.inspect(None, "short_js", location=self.location, model=model)

    async def test_directory_failure_and_pin_per_address(self):
        await self.setup_directory(pin=True)
        self.offline.add("QWEN")
        with self.assertRaises(HandshakeRejected):
            await self.probe()
        self.assertEqual(self.manager.models, ("QWEN", "DEEPSEEK"))
        self.assertIsNone(self.manager.checked_peer)
        cat = await self.probe("DEEPSEEK")
        self.assertEqual(cat.defaults.model, "DEEPSEEK")
        self.assertEqual(self.observed, ["QWEN", "DEEPSEEK"])
        old = self.manager.checked_endpoint
        with self.assertRaises(PermissionError):
            await self.probe("UNKNOWN")
        self.assertIsNone(self.manager.channels.identity(old))
        self.location = await self.listener()
        self.offline.clear()
        self.assertEqual(await self.probe(), CATALOG)
        self.assertTrue(self.manager.checked_peer)
        store = self.manager.config["_trusted"][None]
        self.assertEqual(len(list(store.glob("*.pem"))), 2)
        self.assertFalse(list(store.rglob("*.key")))

    @unittest.skipUnless(LIBRARY, "requires synthetic RTC loopback")
    async def test_selected_model_on_second_check_and_actual_grant(self):
        await self.setup_directory()
        import av

        self.assertEqual(await self.probe(), CATALOG)
        original = self.manager.checked_endpoint
        cat = await self.probe("DEEPSEEK")
        self.assertIsNone(self.manager.channels.identity(original))
        controller = MacController(asyncio.get_running_loop(), self.root)
        self.addCleanup(controller.close)
        for target, replacement in (("check_access", Mock()), ("MacDevice", Mock(return_value=Recorder())),
                                    ("Controls", lambda emit, **kw: LocalStop(emit))):
            self.enterContext(patch("client.platform.macos.session." + target, replacement))
        self.enterContext(patch.object(Target, "validate"))
        self.enterContext(patch("client.platform.macos.capture.native", return_value=SyntheticCapture()))
        async with asyncio.timeout(12):
            view = begin(controller, self.manager, cat, location=self.location, model="DEEPSEEK",
                         preferences=replace(cat.defaults, scale="3/4"))
            self.assertIsInstance(view, MacSessionView)
            try:
                offer, peer = await self.server.accept()
                self.addAsyncCleanup(peer.close)
                self.assertEqual(view.selection.endpoint, (None, self.location, "DEEPSEEK"))
                self.assertEqual(self.observed, ["QWEN", "DEEPSEEK", "DEEPSEEK"])
                self.assertEqual(peer.deployment_model, "DEEPSEEK")
                self.assertEqual(offer.preferences.model, "DEEPSEEK")
                self.assertEqual(offer.transport, "canvas")
                packet = await anext(peer.video())
                self.assertEqual((packet.frame.width, packet.frame.height), (640, 360))
                image, = av.CodecContext.create("h264", "r").decode(av.Packet(packet.data))
                self.assertEqual((image.width, image.height), (480, 288))
            finally:
                view.stop()
                while not view.snapshot().done:
                    await asyncio.sleep(.01)
            self.assertFalse(view.snapshot().error)
            self.assertIsNone(self.manager.checked_endpoint)
