"""Isolated TLS listeners, ephemeral keys and synthetic grants only."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
import os
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.session.connection import SelectedConnection
from client.session.offer import desktop_offer
from client.session.options import DevicePolicy
from deployment.client import ClientLaunch
from deployment.config import load
from deployment.server import desktop_listener
from shared.protocol.desktop import DesktopProfile
from tests.integration.test_combinations import catalog, verify_exchange
from tests.server.fakes import GRANT
from tests.windows_input.test_executor import SCREEN
from transport import listen
from transport.endpoints import DesktopAddress, validate_tls
from transport.trusted import ServerPin, bind_address, resolve


@unittest.skipUnless(find_spec("cryptography"), "ephemeral TLS server identity")
class TrustedLan(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rtc = dict(library=os.environ.get("SKYDIVELIGHT_RTC_LIBRARY", "unused"),
                        bind_address="127.0.0.1", timeout=5)

    def config(self, role, *, name=None, host="127.0.0.1", port=7443, mode=None, extra=""):
        path = self.root / ((name or role) + ".toml")
        access = "" if mode is None else f'[access]\nmode="{mode}"\n'
        path.write_text(access + f'[{role}]\n[network]\nhost="{host}"\nport={port}\n' + extra)
        return dict(load(path), rtc=self.rtc)

    async def start(self, name="server", port=0, multi=False, mode="trusted", server_name=None):
        config = self.config("server", name=name, mode=mode)
        if server_name:
            config["network"]["server_name"] = server_name
        if multi:
            config["models"] = {"DEEPSEEK": {}}
        policy, options = desktop_listener(config, config["server"])

        def callbacks(model):
            async def inspect(peer):
                if peer not in policy:
                    raise PermissionError
                return catalog(model)

            def authorize(peer, offer):
                return peer in policy and not offer.grant.audio

            return inspect, authorize

        routes = {m: callbacks(m) for m in ("QWEN", "DEEPSEEK")} if multi else None
        probe, admit = callbacks("QWEN")
        listener = await listen(**(options | {"port": port}), inspect=probe, authorize=admit,
                                routes=routes, permitted=policy)
        self.addAsyncCleanup(listener.close)
        return listener, policy

    def channels(self, *, mode="trusted", **kwargs):
        client = ClientLaunch(self.config("client", mode=mode, **kwargs))
        channels = SelectedConnection(client.open_channel)
        self.addAsyncCleanup(channels.close)
        return channels

    async def test_trusted_discovery_pins_server_without_creating_client_identity(self):
        listener, policy = await self.start(multi=True)
        addr = DesktopAddress("127.0.0.1", listener.port)
        channels = self.channels()
        first = None, addr
        self.assertEqual(await channels.inspect(first, warm=True), catalog("QWEN"))
        self.assertEqual(channels.models(first), ("QWEN", "DEEPSEEK"))
        self.assertTrue(channels.identity(first))
        self.assertNotIn(None, policy)
        self.assertNotIn(b"unrelated", policy)
        with patch.object(ServerPin, "_discover", side_effect=AssertionError("rediscovery")):
            self.assertEqual(await channels.inspect((None, addr, "DEEPSEEK"), warm=False),
                             catalog("DEEPSEEK"))
            reopened = self.channels(port=listener.port, mode="trusted")
            self.assertEqual(await reopened.inspect(first, warm=False), catalog("QWEN"))
        self.assertEqual(len(list(self.root.rglob("*.key"))), 1)  # server only
        self.assertFalse(list(self.root.rglob("peer-*.pem")))
        self.assertFalse(list(self.root.rglob("requests")))
        with self.assertRaises(ValueError):
            validate_tls(policy.context, False)  # ordinary listeners still require mTLS

    async def test_no_config_client_and_named_destinations_do_not_need_a_device_key(self):
        from deployment.common import arguments
        with patch("deployment.common.Path.home", return_value=self.root), patch("sys.argv", ["client"]):
            _, config, _ = arguments("client")
        self.assertEqual(config["access"]["mode"], "external")
        self.assertNotIn("_trusted", config)
        self.assertFalse(list(self.root.rglob("*.key")))
        path = self.root / "multi.toml"
        path.write_text('[access]\nmode="trusted"\n[network]\n[client]\ndeployment="a"\n'
                        '[deployments.a]\nmodel="QWEN"\nurl="localhost:1"\n'
                        '[deployments.b]\nmodel="QWEN"\nurl="localhost:2"\n')
        launcher = ClientLaunch(dict(load(path), rtc=self.rtc))
        first, other = (launcher.open_channel((route, None)) for route in ("a", "b"))
        self.assertNotEqual(first.tls.folder, other.tls.folder)
        self.assertFalse(list(self.root.rglob("*.key")))

    async def test_application_service_assembles_default_listener_with_real_profiles(self):
        from deployment import server
        from deployment.profiles import Profiles

        config = self.config("server")
        config["server"]["model"] = "QWEN"
        config["cli"] = dict(executable="codex")
        config["foreground"] = dict(socket=str(self.root / "mock"), version="synthetic",
                                    rank=0, lease="synthetic")
        started = asyncio.get_running_loop().create_future()

        async def bind(**options):
            listener = await listen(**(options | {"port": 0}))
            started.set_result(listener.port)
            return listener

        async def probe(profile):
            return catalog(profile.options["settings"].model.name), None

        with patch.object(server, "listen", bind), patch.object(Profiles, "_inspect", probe):
            job = asyncio.create_task(server.host(config))
            try:
                done, _ = await asyncio.wait((job, started), timeout=5, return_when=asyncio.FIRST_COMPLETED)
                if job in done:
                    await job
                port = started.result()
                channels = self.channels(port=port, mode=None)
                self.assertEqual(await channels.inspect((None, None), warm=False), catalog("QWEN"))
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)

    async def test_implicit_mode_reuses_both_tls_identities(self):
        listener, _ = await self.start()
        port = listener.port
        first = self.channels(port=port)
        endpoint = None, DesktopAddress("127.0.0.1", port)
        self.assertEqual(await first.inspect(endpoint, warm=False), catalog("QWEN"))
        await first.close()
        await listener.close()
        server = self.config("server")
        client = self.config("client", port=port)
        for cfg in (server, client):
            self.assertEqual(cfg["access"]["mode"], "trusted")
        await self.start(port=port, mode=None)
        reopened = self.channels(port=port, mode=None)
        with patch.object(ServerPin, "_discover", side_effect=AssertionError("lost server pin")):
            self.assertEqual(await reopened.inspect(endpoint, warm=False), catalog("QWEN"))
        self.assertEqual(self.config("client", name="fresh")["access"]["mode"], "external")

    async def test_substituted_identity_on_same_port_is_rejected(self):
        listener, _ = await self.start()
        port = listener.port
        client = self.channels()
        endpoint = None, DesktopAddress("127.0.0.1", port)
        await client.inspect(endpoint, warm=False)
        [pin] = list((self.root / "certs/client.toml.lan").glob("*.pem"))
        previous = pin.read_bytes()
        await listener.close()
        await self.start("changed", port=port)
        with self.assertRaises(ssl.SSLError):
            await client.inspect(endpoint, warm=False)
        self.assertEqual(previous, pin.read_bytes())

    async def test_wrong_server_name_does_not_create_pin(self):
        listener, _ = await self.start()
        client = self.channels(port=listener.port, extra='server_name="wrong.invalid"\n')
        with self.assertRaises(ssl.SSLError):
            await client.inspect((None, None), warm=False)
        self.assertFalse((self.root / "certs/client.toml.lan").exists())

    @unittest.skipUnless(find_spec("av"), "doctor requires PyAV")
    async def test_doctor_reports_effective_mode_and_pins_only_online(self):
        from deployment.doctor import check
        listener, _ = await self.start()
        config = self.config("client", port=listener.port, mode="trusted")
        # Doctor checks file presence only. Never load a native device library.
        config["client"].update(capture_library=__file__, platform="windows", target="desktop")
        config["rtc"] = dict(self.rtc, library=__file__)
        self.assertEqual((await check("client", config))["desktop_access"], "trusted")
        self.assertFalse(config["_trusted"][None].exists())
        report = await check("client", config, online=True)
        self.assertEqual((report["desktop_access"], report["model"]), ("trusted", "QWEN"))
        self.assertTrue(config["_trusted"][None].exists())

    async def test_retired_modes_do_not_silently_allow_anonymous_peers(self):
        for role in ("server", "client"):
            for mode in ("approval", "ssh"):
                with self.subTest(role=role, mode=mode), self.assertRaises(ValueError):
                    self.config(role, mode=mode)

    def test_url_template_is_independent_of_platform_and_dialect(self):
        from deployment.profiles import DESKTOP_SUPPORT
        template = Path(__file__).parents[2] / "deployment/examples/url-server.toml"
        config = load(template)
        self.assertEqual(config["access"]["mode"], "external")
        self.assertFalse(config["server"]["allow_input"])
        self.assertFalse(config["server"]["allow_overlay"])
        support = DESKTOP_SUPPORT
        for platform in ("windows", "macos", "linux"):
            self.assertTrue(support.accepts(platform, "short_js"))
            self.assertFalse(support.accepts(platform, "legacy"))

    async def test_external_defaults_never_create_a_store_or_downgrade_tls(self):
        listener, _ = await self.start(mode=None)
        client = self.channels(port=listener.port, mode=None)
        await client.inspect((None, None), warm=False)
        old = client.identity((None, None))
        self.assertTrue(old)
        port = listener.port
        await listener.close()
        await self.start("replacement", port=port, mode=None)
        with self.assertRaisesRegex(PermissionError, "instance changed"):
            await client.connect((None, None), Mock())
        await client.inspect((None, None), warm=False)
        self.assertNotEqual(client.identity((None, None)), old)
        self.assertFalse((self.root / "certs").exists())
        for role in ("server", "client"):
            for field in ("ca", "certificate", "key", "server_name"):
                with self.assertRaises(ValueError):
                    self.config(role, mode="external", extra=f'{field}="configured"\n')
        tls, _ = await self.start("tls")
        with self.assertRaises((ConnectionError, asyncio.IncompleteReadError)):
            await self.channels(port=tls.port, mode="external").inspect((None, None), warm=False)
        with self.assertRaises((ConnectionError, PermissionError, asyncio.IncompleteReadError)):
            await self.channels(port=port, mode="trusted").inspect((None, None), warm=False)

    def test_manual_or_partial_pki_is_never_overwritten(self):
        for field in ("ca", "key", "certificate"):
            config = self.config("client", extra=f'{field}="configured"\n')
            self.assertEqual(config["access"]["mode"], "manual")
            self.assertNotIn("_trusted", config)
            self.assertEqual(Path(config["network"][field]).name, "configured")

    async def test_bind_addresses_and_mixed_dns(self):
        from ipaddress import ip_address
        for block in ((10, 5, 6, 7), (172, 16, 0, 1), (172, 31, 1, 2), (192, 168, 15, 7)):
            ip = str(ip_address(bytes(block)))
            self.assertEqual(bind_address(ip), ip)
        for ip in ("127.0.0.1", "::1", "fd00::1", "0.0.0.0", "::", "203.0.113.7", "2001:db8::7",
                   "::ffff:127.0.0.1", "224.0.0.1", "169.254.2.3"):
            self.assertEqual(bind_address(ip), str(ip_address(ip)))
        for ips in (("127.0.0.1", "203.0.113.7"), ("2001:db8::7", "::1")):
            answers = [(None, None, None, None, (ip, 7443)) for ip in ips]
            with patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=answers) as lookup:
                self.assertEqual(await resolve("server.invalid", 7443), ips[0])
                lookup.assert_awaited_once()
        with patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=[]):
            with self.assertRaises(OSError):
                await resolve("missing.invalid", 7443)
        _, settings = desktop_listener(self.config("server", host="0.0.0.0"), {})
        self.assertEqual(settings["host"], "0.0.0.0")

    async def test_dns_name_and_distinct_listener_ip_with_real_tls(self):
        name = "agent.example.org"
        listener, _ = await self.start(server_name=name)
        channels = self.channels()
        endpoint = None, DesktopAddress(name, listener.port)
        answers = [(None, None, None, None, (ip, listener.port)) for ip in ("203.0.113.7", "127.0.0.1")]
        dial = asyncio.open_connection

        async def loopback(host, port, **kwargs):
            self.assertEqual((host, port), ("203.0.113.7", listener.port))
            return await dial("127.0.0.1", port, **kwargs)

        with (patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=answers) as lookup,
              patch.object(asyncio, "open_connection", side_effect=loopback) as connect):
            self.assertEqual(await channels.inspect(endpoint, warm=False), catalog("QWEN"))
            self.assertEqual(await channels.inspect(endpoint, warm=False), catalog("QWEN"))
            self.assertEqual(lookup.await_count, 2)
            self.assertEqual(connect.await_count, 3)  # one discovery, two TLS connections
        with self.assertRaises(ssl.SSLCertVerificationError):
            await channels.inspect((None, DesktopAddress("127.0.0.1", listener.port)), warm=False)

    async def test_any_address_still_requires_listener_tls(self):
        from transport.gate import Gate
        _, policy = await self.start()
        gate = Gate()
        gate.pending = set()
        gate.lan, gate.timeout = policy, 1
        gate.prefix, gate.limit = b"s", 65536
        gate.incoming, gate.tls_for_peer = Mock(), policy.tls_for_peer
        for remote, local in (("203.0.113.5", "127.0.0.1"), ("127.0.0.1", "203.0.113.5")):
            sock = Mock()
            sock.getpeername.return_value = (remote, 3333)
            sock.getsockname.return_value = (local, 7443)
            with patch.object(asyncio.get_running_loop(), "connect_accepted_socket", AsyncMock()) as connect:
                sock.recv.return_value = b"G"
                await gate._dispatch(sock)
                connect.assert_not_awaited()
                sock.close.assert_called_once()
                sock.recv.return_value = b"\x16"
                await gate._dispatch(sock)
                connect.assert_awaited_once()
                self.assertIs(connect.await_args.kwargs["ssl"], policy.context)
            writer = Mock()
            tls = Mock(context=policy.context)
            writer.get_extra_info.side_effect = {"ssl_object": tls,
                "peername": sock.getpeername(), "sockname": sock.getsockname()}.__getitem__
            self.assertIn(policy.peer(writer), policy)
            tls.context = object()
            with self.assertRaisesRegex(ValueError, "wrong trusted listener context"):
                policy.peer(writer)

    def test_implicit_tls_and_separate_external_addresses(self):
        for role in ("server", "client"):
            self.assertEqual(self.config(role)["access"]["mode"], "external")
            with self.assertRaises(ValueError):
                self.config(role, mode="external", extra='server_name="old"\n')
            self.assertEqual(self.config(role, extra='server_name="old"\n')["access"]["mode"], "trusted")
            path = self.root / (role + ".toml")
            path.write_text(f'[{role}]\n[network]\nurl="tls://example.org:7443"\n')
            self.assertEqual(load(path)["access"]["mode"], "trusted")
            (self.root / "certs" / (role + ".toml.lan")).mkdir(parents=True)
            self.assertEqual(self.config(role)["access"]["mode"], "external")
            self.assertEqual(self.config(role, mode="external")["access"]["mode"], "external")

    async def test_access_policy_does_not_inspect_unrelated_directories(self):
        path = self.root / "server.toml"
        self.config("server")
        from deployment.config import read_config, desktop_mode
        raw = read_config(path)
        with patch.object(Path, "lstat", side_effect=AssertionError("unexpected lookup")):
            self.assertEqual(desktop_mode(raw, path), "external")
        self.assertEqual(desktop_mode(dict(raw, server={"client_certificates": []}), path), "manual")

    async def test_explicit_modes_fail_closed(self):
        for role in ("server", "client"):
            with self.subTest(role=role):
                self.assertEqual(self.config(role)["access"]["mode"], "external")
                self.assertIn("_trusted", self.config(role, mode="trusted"))
                self.assertNotIn("_trusted", self.config(role, mode="manual"))
                self.assertNotIn("_trusted", self.config(role, extra='ca="manual.pem"\n'))
                with self.assertRaises(ValueError):
                    self.config(role, mode="trusted", extra='certificate="manual.pem"\n')
                with self.assertRaises(ValueError):
                    self.config(role, mode="unknown")
        with self.assertRaises(ValueError):
            self.config("client", extra='[_trusted]\nfoo="override"\n')

    @unittest.skipUnless(os.environ.get("SKYDIVELIGHT_RTC_LIBRARY"), "synthetic RTC library")
    async def test_warm_preflight_two_models_keeps_grants_and_recording_independent(self):
        listener, _ = await self.start(multi=True)
        config = self.config("client", port=listener.port)
        client = self.channels(port=listener.port)
        options = DevicePolicy.from_config(config).select("short_js")
        for epoch, model in enumerate(("QWEN", "DEEPSEEK"), 1):
            key = None, None, model
            await client.inspect(key, warm=True)
            grant = replace(GRANT, scope=replace(GRANT.scope, epoch=epoch),
                            input=False, audio=False, overlay=False)
            offer = desktop_offer(grant, SCREEN, options, profile=DesktopProfile(
                "windows", "desktop", "short_js", options.timeline))
            peer = await client.connect(key, offer)
            try:
                incoming, server = await asyncio.wait_for(listener.accept(), 5)
                try:
                    self.assertEqual(server.deployment_model, model)
                    self.assertIsNone(server.device_id)
                    self.assertEqual(incoming, offer)
                    self.assertFalse(incoming.grant.input or incoming.grant.audio)
                finally:
                    await server.close()
            finally:
                await peer.close()

    @unittest.skipUnless(os.environ.get("SKYDIVELIGHT_RTC_LIBRARY"), "synthetic RTC library")
    async def test_direct_model_platform_and_protocol_matrix(self):
        await self.matrix(None)
        self.assertFalse((self.root / "certs").exists())
        await self.matrix("trusted")

    async def matrix(self, mode):
        listener, _ = await self.start(multi=True, mode=mode)
        channels = self.channels(port=listener.port, mode=mode)
        cases = product(("QWEN", "DEEPSEEK"), ("windows", "macos", "linux"), ("short_js",))
        for epoch, (model, platform, language) in enumerate(cases, 1):
            with self.subTest(model=model, platform=platform, language=language):
                async with asyncio.timeout(15):
                    key = None, None, model
                    capabilities = await channels.inspect(key, warm=True)
                    self.assertTrue(capabilities.support.accepts(platform, language))
                    options = DevicePolicy.from_config({"client": {"platform": platform}}).select(language)
                    profile = DesktopProfile.for_device(platform, "window", language, timeline=options.timeline)
                    grant = replace(GRANT, scope=replace(GRANT.scope, epoch=epoch), audio=False)
                    offer = desktop_offer(grant, SCREEN, options, profile=profile,
                                          preferences=capabilities.defaults)
                    client = await channels.connect(key, offer)
                    self.addAsyncCleanup(client.close)
                    accepted, peer = await listener.accept()
                    self.addAsyncCleanup(peer.close)
                    self.assertIsNone(peer.device_id)
                    self.assertEqual(peer.deployment_model, model)
                    self.assertEqual(accepted, offer)
                    await verify_exchange(self, accepted, options, client, peer)
                    await client.close()
                    await peer.close()
