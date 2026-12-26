"""Local endpoint edits with synthetic catalogs and two real mTLS listeners."""
import asyncio
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
import sys
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from client.app.preferences import ProfileSettings
from deployment.addresses import DesktopAddress
from deployment.client import _addresses, destinations
from deployment.common import arguments, transport
from deployment.client import launch
from transport import listen
from tests.integration.test_combinations import catalog
from tests.rtc.credentials import contexts


class Addresses(unittest.TestCase):
    def test_named_profiles_and_explicit_tls_name(self):
        config = dict(client=dict(deployment="a"), network={}, deployments={
            "a": dict(model="QWEN", url="skydivelight://first.invalid"),
            "b": dict(model="QWEN", url="skydivelight://second.invalid", server_name="peer.invalid")})
        routes = destinations(config)
        other = DesktopAddress.parse("new.invalid:8123")
        self.assertEqual(routes["a"].at(other).network["server_name"], "new.invalid")
        self.assertEqual(routes["b"].at(other).network["server_name"], "peer.invalid")
        self.assertEqual(routes["b"].network["host"], "second.invalid")
        self.assertEqual(DesktopAddress.parse("[::1]:7444").url, "skydivelight://[::1]:7444")
        self.assertEqual(DesktopAddress.parse("tls://EXAMPLE.org").url, "skydivelight://example.org:7443")
        with self.assertRaises(ValueError):
            DesktopAddress.parse("tls://example.org", allow_tls_url=False)
        for bad in ("", "https://unexpected", "a/b", "a?token=x", "user:pass@other", "a:65536", "a:0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                DesktopAddress.parse(bad)

        folder = self.enterContext(TemporaryDirectory())
        def settings():
            return ProfileSettings(None, folder, "en", deployments={"a": "QWEN", "b": "QWEN"},
                                   deployment="a", addresses={k: (v.location, k) for k,v in routes.items()})
        prefs = settings()
        prefs.load(catalog("QWEN"))
        prefs.set_address(other.url)
        self.assertIsNone(prefs.catalog)
        with self.assertRaises(PermissionError):
            prefs.validate()
        self.assertEqual(settings().endpoint, ("a", other))
        prefs.switch("b")
        self.assertEqual(prefs.endpoint, ("b", routes["b"].location))
        prefs.switch("a")
        prefs.set_address(None)
        self.assertEqual(settings().endpoint, ("a", routes["a"].location))
        self.assertFalse(list(Path(folder).glob("endpoint-*.json")))

    def test_address_override_preserves_explicit_tls_identity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for role in ("client", "server"):
            config = root / (role + ".toml")
            config.write_text(f'[{role}]\n[network]\nhost="localhost"\nport=7443\nserver_name="peer.invalid"\n')
            with patch.object(sys, "argv", ["desktop", str(config), "--url", "new.invalid:7444"]):
                _, settings, override = arguments(role)
            self.assertTrue(override)
            self.assertEqual(settings["network"], dict(url="new.invalid:7444", server_name="peer.invalid"))
            self.assertEqual(settings["access"]["mode"], "trusted")

    def test_saved_destination_is_scoped_to_transport_and_tls_identity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        original = DesktopAddress.parse("box.invalid:7443")
        saved = DesktopAddress.parse("other.invalid:8222")

        def settings(mode, store=None, cert=None):
            cfg = dict(network=dict(url=original.url), client={}, access=dict(mode=mode))
            if store:
                cfg["_trusted"] = {None: root / store}
            if cert:
                cfg["network"].update(certificate=cert, ca="ca.pem")
            return ProfileSettings(None, root, "en", addresses=_addresses(destinations(cfg), cfg))

        settings("trusted", "alpha").set_address(saved.url)
        self.assertEqual(settings("trusted", "alpha").endpoint, (None, saved))
        self.assertEqual(settings("trusted", "beta").endpoint, (None, original))
        self.assertEqual(settings("external").endpoint, (None, original))
        settings("manual", cert="one.pem").set_address(saved.url)
        self.assertEqual(settings("manual", cert="two.pem").endpoint, (None, original))
        self.assertEqual(settings("manual", cert="one.pem").endpoint, (None, saved))

    def test_late_probe_cannot_validate_changed_address(self):
        probe = AsyncMock(return_value=catalog("QWEN"))
        prefs = ProfileSettings(probe, self.enterContext(TemporaryDirectory()), "en", loop=object(),
                                addresses={None: (DesktopAddress.parse("one.invalid"), "one")})
        with patch("client.app._preflight.asyncio.run_coroutine_threadsafe") as schedule:
            self.assertFalse(prefs.poll())
            asyncio.run(schedule.call_args.args[0])  # old reply is waiting for the UI
            prefs.set_address("two.invalid")
            self.assertFalse(prefs.pending)
            self.assertFalse(prefs.poll())
            self.assertTrue(prefs.pending)
            self.assertIsNone(prefs.catalog)
            asyncio.run(schedule.call_args.args[0])
            self.assertTrue(prefs.poll())
        self.assertEqual([call.args[0][1].host for call in probe.await_args_list],
                         ["one.invalid", "two.invalid"])
        self.assertFalse(prefs.pending)


@unittest.skipUnless(find_spec("cryptography"), "ephemeral test certificates")
class AddressHandshake(unittest.IsolatedAsyncioTestCase):
    async def test_same_route_rechecks_identity_and_cannot_inherit_grant(self):
        _, _, identity, folder = contexts(self)
        net = dict(host="127.0.0.1", port=0, server_name="localhost", ca=folder / "ca.pem")
        rtc = dict(library="unused", bind_address="127.0.0.1", timeout=4)
        server = transport(dict(network=dict(net, certificate=folder / "localhost", key=folder / "localhost"),
                                rtc=rtc), client=False)
        hits = []
        async def listener(index):
            async def inspect(peer):
                self.assertEqual(peer, identity)
                hits.append(index)
                return catalog("QWEN")
            endpoint = await listen(**server, authorize=lambda *_: False, inspect=inspect)
            self.addAsyncCleanup(endpoint.close)
            return endpoint.port
        first, second = await listener(1), await listener(2)
        config = dict(network=dict(net, port=first, certificate=folder / "client", key=folder / "client"),
                      rtc=rtc, client=dict(target="desktop",
                                           expected_model="QWEN", preferences_path=str(folder)))
        self.enterContext(patch("client.app.desktop_worker", return_value=nullcontext(asyncio.get_running_loop())))
        self.enterContext(patch("client.media.av.AvEncoder.probe", new_callable=AsyncMock))
        panel = self.enterContext(patch("client.app.run_panel"))
        launch(config)
        prefs = panel.call_args.kwargs["settings"]
        prefs.layout = lambda: ((0, 0, 1280, 720),)
        prefs.local = type(prefs.local)(warm_check=False)
        prefs.load(await prefs.inspect())
        self.assertFalse(hasattr(prefs, "permission_choice"))
        prefs.set_address(f"127.0.0.1:{second}")
        prefs.load(await prefs.inspect())
        self.assertFalse(list(folder.rglob("permissions-*.json")))
        prefs.set_address(None)
        prefs.load(await prefs.inspect())
        self.assertEqual(hits, [1, 2, 1])


@unittest.skipUnless(sys.platform == "win32" and os.getenv("SKYDIVELIGHT_TEST_WINDOW") == "1",
                     "requires opt-in Tk windows")
class AddressUI(unittest.TestCase):
    def test_offline_single_profile_draft_and_reset(self):
        import tkinter as tk
        from tkinter import ttk
        from client.app.windows import _theme
        from client.app.windows._panel import Panel
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        default = DesktopAddress.parse("original.invalid")
        prefs = ProfileSettings(None, self.enterContext(TemporaryDirectory()), "zh",
                                addresses={None: (default, "profile")})
        panel = Panel(root, tk, ttk, None, None, "Test", "Test", None, "zh",
                      settings=prefs, icons=_theme.install(root, tk, ttk))
        panel.configure_button.invoke()
        self.assertEqual(panel.page, "settings")
        self.assertEqual(panel.address_entry.get(), default.authority)
        def edit(text):
            panel.address_entry.delete(0, "end")
            panel.address_entry.insert(0, text)
        edit("https://wrong.invalid")
        panel._done()
        self.assertEqual(panel.page, "settings")
        self.assertEqual(prefs.endpoint[1], default)
        edit("other.invalid:9000")
        prefs.load(catalog("QWEN"))
        panel._checked()
        self.assertEqual(panel.address_entry.get(), "other.invalid:9000")
        self.assertTrue(panel._apply_address())
        self.assertEqual(panel.address_entry.get(), "other.invalid:9000")
        self.assertEqual(prefs.endpoint[1].url, "skydivelight://other.invalid:9000")
        self.assertTrue(panel.start_button.instate(["disabled"]))
        self.assertTrue(panel._apply_address(reset=True))
        self.assertEqual(panel.address_entry.get(), default.authority)
        self.assertIsNone(panel.view)

    def test_first_contact_and_model_picker_never_begin_sharing(self):
        import tkinter as tk
        from tkinter import ttk
        from unittest.mock import Mock
        from client.app.windows import _theme
        from client.app.windows._panel import Panel
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        target = DesktopAddress.parse("desk.invalid:7443")
        directory = self.enterContext(TemporaryDirectory())
        prefs = ProfileSettings(None, directory, "en", addresses={None: (target, "profile")},
                                directory=lambda _: ("QWEN", "DEEPSEEK"))
        start = Mock()
        panel = Panel(root, tk, ttk, None, start, "Test", "Test", None, "en",
                      settings=prefs, icons=_theme.install(root, tk, ttk))
        panel._checked()
        panel.configure_button.invoke()
        self.assertTrue(panel.start_button.instate(["disabled"]))
        prefs.models = ("QWEN", "DEEPSEEK")
        prefs.load(catalog("QWEN"))
        panel._checked()
        self.assertEqual(tuple(panel.destination["values"]), ("Qwen4", "DeepSeek"))
        panel._change("model", "DEEPSEEK")
        self.assertEqual(prefs.endpoint, (None, target, "DEEPSEEK"))
        self.assertIsNone(prefs.catalog)
        self.assertTrue(panel.start_button.instate(["disabled"]))
        saved = ProfileSettings(None, directory, "en", addresses={None: (target, "profile")},
                                directory=lambda _: ("QWEN", "DEEPSEEK"))
        self.assertEqual(saved.endpoint, prefs.endpoint)
        start.assert_not_called()
