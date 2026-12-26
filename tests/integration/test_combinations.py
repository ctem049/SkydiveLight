"""Independent deployment, device and language axes. No desktop or inference service."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
import os
import unittest
from unittest.mock import AsyncMock, patch

from client.app.preferences import ProfileSettings
from client.input.contract import Binding, decode as validate
from client.session.connection import SelectedConnection
from client.session.offer import desktop_offer
from client.session.options import DevicePolicy
from deployment.addresses import destinations
from deployment.client import client_transport, launch
from deployment.common import transport
from deployment.server import permits
from deployment.live import Endpoint
from deployment.profiles import DESKTOP_SUPPORT
from transport import Connection, inspect_service, listen
from inference.models import Model
from shared.actions.dialects import DIALECTS
from shared.events import AnnotationState, Receipt
from shared.protocol.desktop import DesktopCatalog, DesktopProfile, DesktopSupport, PLATFORMS
from shared.protocol.preferences import MODELS, Preferences
from shared.wire import decode, encode
from tests.rtc.credentials import contexts
from tests.server.fakes import GRANT, view
from tests.server.test_actions import command
from tests.windows_input.test_executor import SCREEN
from .test_deployment import SETTINGS, assemble
from .test_timed_actions import commands, fragment


POLICY = dict(platforms=list(PLATFORMS), action_protocols=list(DIALECTS), allow_input=True,
              allow_overlay=True, asr_socket="synthetic")


def catalog(model, **changes):
    return DesktopCatalog(Preferences(model, "en", 1., True, "fixed", 128),
                          ("language",), 128, True, True, True,
                          DesktopSupport(tuple(changes.get("platforms", PLATFORMS)),
                                         tuple(changes.get("action_protocols", DESKTOP_SUPPORT.action_protocols))))


class Combinations(unittest.TestCase):
    def test_menu_hints_are_optional_strict_and_not_an_allowlist(self):
        base = catalog("QWEN")
        self.assertNotIn(b"suggested_", encode(base))
        current = replace(base.defaults, thinking=77)
        self.assertIn(64, base.thinking_choices(current))
        newer = replace(base, editable=("language", "thinking"), suggested_thinking=(32,))
        self.assertEqual(decode(encode(newer)), newer)
        self.assertEqual(newer.thinking_choices(current), (32, 77, 128))
        self.assertEqual(newer.check(current), current)
        with self.assertRaises(PermissionError):
            base.check(current)  # thinking locked
        with self.assertRaises(PermissionError):
            newer.check(replace(current, hz=2.75))
        with self.assertRaises(ValueError):
            replace(base, editable=("hz",))
        for bad in ((0,), (129,), (1, 1), (True,), (float("nan"),), tuple(range(65))):
            with self.assertRaises(ValueError):
                replace(base, suggested_thinking=bad)

    def test_model_platform_target_and_language(self):
        self.assertEqual(set(MODELS), {model.name for model in Model})
        targets = ("desktop", "display", "window")
        binding = Binding.make(view(10).source, SCREEN)
        for model, platform, target in product(Model, PLATFORMS, targets):
            policy = DevicePolicy.from_config({"client": {"platform": platform}})
            points = []
            for language in DIALECTS:
                with self.subTest(model=model.name, platform=platform, target=target, language=language):
                    options = policy.select(language)
                    profile = DesktopProfile.for_device(platform, target, language, timeline=options.timeline)
                    offer = decode(encode(desktop_offer(GRANT, SCREEN, options, profile=profile)))
                    self.assertTrue(permits(POLICY, {b"id"}, b"id", offer))
                    for key in ("platforms", "action_protocols"):
                        self.assertTrue(permits(POLICY | {key: []}, {b"id"}, b"id", offer))
                    self.assertFalse(permits(POLICY | {"allow_input": False}, {b"id"}, b"id", offer))
                    self.assertFalse(permits(POLICY, {b"id"}, b"other", offer))
                    endpoint = Endpoint.from_offer(offer, scale="1/2")
                    h = assemble(replace(SETTINGS, model=model), endpoint).harness
                    tools = [t["function"]["name"] for t in h.tools]
                    self.assertEqual(tools, ["js"])
                    call = fragment("click(80,50)")
                    action, = commands(h.actions, call)
                    first, *_ = validate(decode(encode(action)), binding, options)
                    points.append(first.motions[0].points[0] if options.timeline else first.point)
            self.assertEqual(points, [(-352, -50)])

    def test_configuration_is_not_a_platform_emulator(self):
        with patch("client.app.run_panel") as panel:
            for name in ("macos", "linux"):
                with self.assertRaisesRegex(ValueError, "native panel"):
                    launch({"client": {"platform": name}})
        panel.assert_not_called()
        for bad in ({"platforms": "windows"}, {"platforms": ["other"]},
                    {"action_protocols": ["legacy", "legacy"]}, {"action_protocols": ["old_js"]}):
            with self.assertRaises(ValueError):
                catalog("QWEN", **bad)
        self.assertEqual(DESKTOP_SUPPORT.action_protocols, ("short_js",))

    def test_explicit_selection_and_model_pin(self):
        config = dict(network=dict(host="localhost", server_name="localhost"),
                      client=dict(deployment="a"),
                      deployments=dict(a=dict(model="QWEN", port=11), b=dict(model="QWEN", port=12)))
        self.assertEqual(destinations(config)["b"].network["port"], 12)
        for override in (dict(deployment="missing"), dict(preflight=False), dict(expected_model="QWEN")):
            with self.assertRaises(ValueError):
                destinations(config | {"client": config["client"] | override})
        for override in (dict(action_protocol="short_js"), dict(platform="windows"),
                         dict(model="unknown"), dict(port=0)):
            with self.assertRaises(ValueError):
                destinations(config | {"deployments": {"a": config["deployments"]["a"] | override}})


class Ownership(unittest.IsolatedAsyncioTestCase):
    async def test_failed_refresh_retires_identity_and_blocks_a_stale_start(self):
        channel = AsyncMock(host="lab", port=1, inspected_peer="pin")
        channel.inspect.side_effect = [catalog("QWEN"), OSError("offline"), catalog("QWEN")]
        manager = SelectedConnection(lambda _: channel)
        self.addAsyncCleanup(manager.close)
        await manager.inspect("one", warm=True)
        self.assertIsNotNone(manager.identity("one"))
        with self.assertRaises(OSError):
            await manager.inspect("one", warm=True)
        self.assertIsNone(manager.identity("one"))
        with self.assertRaises(PermissionError):
            await manager.connect("one", None)
        channel.connect.assert_not_awaited()
        await manager.inspect("one", warm=False)
        await manager.connect("one", None)
        channel.connect.assert_awaited_once()

    async def test_retirement_remains_active_until_the_writer_has_drained(self):
        channel = AsyncMock()
        channel.inspect.return_value = catalog("QWEN")
        draining, release = asyncio.Event(), asyncio.Event()

        async def close():
            draining.set()
            await release.wait()

        channel.close.side_effect = close
        manager = SelectedConnection(lambda _: channel)
        await manager.inspect("lab", warm=True)
        retire = asyncio.create_task(manager.close())
        try:
            await asyncio.wait_for(draining.wait(), 2)
            self.assertTrue(manager.active)
            self.assertIsNone(manager.identity("lab"))
        finally:
            release.set()
            await retire
        self.assertFalse(manager.active)

    async def test_close_failure_detaches_old_channel_before_next_inspection(self):
        old, new = AsyncMock(), AsyncMock()
        old.close.side_effect = OSError("close failed")
        old.inspect.return_value = new.inspect.return_value = catalog("QWEN")
        pool = iter((old, new))
        manager = SelectedConnection(lambda _: next(pool))
        await manager.inspect("lab", warm=False)
        with self.assertRaisesRegex(OSError, "close failed"):
            await manager.close()
        self.assertFalse(manager.active)
        await manager.close()
        await manager.inspect("lab", warm=False)
        await manager.close()
        old.close.assert_awaited_once()
        new.close.assert_awaited_once()

    async def test_handshake_has_single_owner_and_no_automatic_replay(self):
        channel = AsyncMock()
        started, release = asyncio.Event(), asyncio.Event()

        async def pending(offer):
            started.set()
            await release.wait()
            raise PermissionError("denied")

        channel.inspect.return_value = catalog("QWEN")
        channel.connect.side_effect = pending
        manager = SelectedConnection(lambda _: channel)
        self.addAsyncCleanup(manager.close)
        await manager.inspect("lab", warm=True)
        first = asyncio.create_task(manager.connect("lab", None))
        try:
            async with asyncio.timeout(2):
                await started.wait()
                with self.assertRaises(PermissionError):
                    await manager.connect("lab", None)
                with self.assertRaises(PermissionError):
                    await manager.inspect("lab", warm=True)
        finally:
            release.set()
            with self.assertRaisesRegex(PermissionError, "denied"):
                await first
        with self.assertRaises(PermissionError):
            await manager.connect("lab", None)
        channel.connect.assert_awaited_once()

    async def test_third_selection_cannot_cancel_cleanup_for_the_first(self):
        active, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        ended = []

        async def blocked(*, warm):
            active.set()
            try:
                await asyncio.Event().wait()
            finally:
                draining.set()
                await release.wait()
                ended.append("released")

        first, third = AsyncMock(), AsyncMock()
        first.inspect.side_effect = blocked
        first.close.side_effect = lambda: ended.append("closed")
        third.inspect.return_value = catalog("QWEN")
        channels = SelectedConnection({"a": first, "c": third}.__getitem__)
        self.addAsyncCleanup(channels.close)
        self.addCleanup(release.set)
        async with asyncio.timeout(3):
            a = asyncio.create_task(channels.inspect("a", warm=True))
            await active.wait()
            a.cancel()
            b = asyncio.create_task(channels.inspect("b", warm=True))
            await draining.wait()
            b.cancel()
            c = asyncio.create_task(channels.inspect("c", warm=True))
            await asyncio.sleep(0)
            third.inspect.assert_not_called()
            release.set()
            self.assertEqual(await c, catalog("QWEN"))
            for previous in (a, b):
                with self.assertRaises(asyncio.CancelledError):
                    await previous
            self.assertEqual(ended, ["released", "closed"])


@unittest.skipUnless(find_spec("cryptography"), "ephemeral test certificates")
class Discovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old_client, self.old_server, self.identity, self.folder = contexts(self)
        net = dict(ca=self.folder / "ca.pem", host="127.0.0.1", port=0, server_name="localhost")
        rtc = dict(library=os.getenv("SKYDIVELIGHT_RTC_LIBRARY", "unused"), bind_address="127.0.0.1", timeout=6)
        self.config = dict(network=dict(net, certificate=self.folder / "client", key=self.folder / "client"),
                           client=dict(deployment="QWEN"), deployments={}, rtc=rtc)
        path = self.folder / "localhost"
        self.server = transport(dict(network=dict(net, certificate=path, key=path), rtc=rtc), client=False)

    async def test_thresholds_negotiated_only_with_compatible_clients(self):
        base = catalog("DEEPSEEK")
        base = replace(base, editable=(*base.editable, "scale"))
        extended = replace(base, thresholds=(393216, 65536), editable=(*base.editable, "compaction"))
        automatic = replace(extended, defaults=replace(base.defaults, scale="auto"))

        suggested = replace(automatic, suggested_thinking=(8, 64))

        bilingual = replace(suggested, editable=(*suggested.editable, "asr_language"))

        async def probe(cert):
            return bilingual

        server = await listen(**self.server, authorize=lambda *_: False, inspect=probe)
        self.addAsyncCleanup(server.close)
        for protocol in (None, "skydivelight-desktop-catalog/1", ""):
            opts = transport(self.config, client=True)
            opts["port"] = server.port
            opts["server_hostname"] = self.config["network"]["server_name"]
            if protocol is not None:
                opts["tls"].set_alpn_protocols([protocol] if protocol else [])
                with self.assertRaisesRegex(ValueError, "desktop protocol"):
                    await inspect_service(**opts)
            else:
                self.assertEqual(await inspect_service(**opts), bilingual)


    async def test_negotiated_preflight_error_has_no_raw_text(self):
        from shared.protocol.failures import HandshakeRejected, Rejection

        async def probe(cert):
            self.assertEqual(cert, self.identity)
            raise HandshakeRejected(Rejection.UNAVAILABLE) from ValueError("private diagnostic")

        server = await listen(**self.server, authorize=lambda *_: False, inspect=probe)
        self.addAsyncCleanup(server.close)
        opts = transport(self.config, client=True)
        opts.update(port=server.port, server_hostname="localhost")
        with self.assertRaises(HandshakeRejected) as error:
            await inspect_service(**opts)
        self.assertEqual(str(error.exception), "desktop.unavailable")

    async def test_named_deployments_use_real_mutual_tls_and_replace_only_the_selected_connection(self):
        config = self.config
        config["client"]["deployment"] = "primary"
        primary = catalog("QWEN")
        both = catalog("DEEPSEEK")
        listeners = []
        for name, profile in (("primary", primary), ("second", both), ("same", primary)):
            async def probe(cert, result=profile):
                self.assertEqual(cert, self.identity)
                return result
            params = self.server if name != "same" else dict(self.server, tls=self.old_server)
            listener = await listen(**params, authorize=lambda *_: False, inspect=probe)
            self.addAsyncCleanup(listener.close)
            listeners.append(listener)
            config["deployments"][name] = dict(model=profile.defaults.model, port=listener.port)

        routes = destinations(config)
        opened = []

        def open_channel(name):
            channel = Connection(**client_transport(config, routes[name]))
            opened.append(channel)
            return channel
        channels = SelectedConnection(open_channel)
        self.addAsyncCleanup(channels.close)
        self.assertEqual(await channels.inspect("primary", warm=True), primary)
        first, = opened
        stream = first._prepared[1]
        self.assertEqual(await channels.inspect("primary", warm=True), primary)
        self.assertIs(stream, first._prepared[1])
        self.assertEqual(await channels.inspect("second", warm=True), both)
        self.assertTrue(stream.is_closing())
        with self.assertRaises(PermissionError):
            await channels.connect("primary", None)
        self.assertEqual(await channels.inspect("same", warm=False), primary)
        alternate = dict(client_transport(config, routes["primary"]), tls=self.old_client)
        self.assertEqual(await inspect_service(**alternate), primary)
        for listener in listeners:
            self.assertFalse(listener._epochs or listener._active or listener._peers)

    async def test_blocked_probe_is_retired_on_switch_or_close(self):
        for warm, transition in product((True, False), ("select", "close", "ui")):
            with self.subTest(warm=warm, transition=transition):
                await self.retire_probe(warm, transition)

    async def retire_probe(self, warm, transition):
        waiting, release = asyncio.Event(), asyncio.Event()
        for name in MODELS:
            async def probe(cert, model=name):
                if model == "QWEN":
                    waiting.set()
                    await release.wait()
                return catalog(model)

            listener = await listen(**self.server, authorize=lambda *_: False, inspect=probe)
            self.addAsyncCleanup(listener.close)
            self.config["deployments"][name] = dict(model=name, port=listener.port)

        routes = destinations(self.config)
        channels = SelectedConnection(lambda key: Connection(**client_transport(self.config, routes[key])))
        self.addAsyncCleanup(channels.close)
        self.addCleanup(release.set)
        # Keep the first server blocked until the second is usable. No sleep-based
        # performance assertion. The outer deadline is shorter than either TLS timeout.
        async with asyncio.timeout(3):
            if transition == "ui":
                async def check(endpoint, **options):
                    return await channels.inspect(endpoint[0], warm=warm)
                prefs = ProfileSettings(check, self.folder, "en", loop=asyncio.get_running_loop(),
                                        deployments={k: v.model for k, v in routes.items()}, deployment="QWEN")
                prefs.poll()
                await waiting.wait()
                prefs.switch("DEEPSEEK")
                while not prefs.catalog:
                    prefs.poll()
                    await asyncio.sleep(.005)
                self.assertEqual(prefs.catalog.defaults.model, "DEEPSEEK")
                self.assertFalse(prefs.pending)
            else:
                old = asyncio.create_task(channels.inspect("QWEN", warm=warm))
                await waiting.wait()
                if transition == "close":
                    await channels.close()
                    self.assertFalse(channels.active)
                else:
                    self.assertEqual(await channels.inspect("DEEPSEEK", warm=warm), catalog("DEEPSEEK"))
                with self.assertRaises(asyncio.CancelledError):
                    await old
        release.set()
        await channels.close()

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY"), "libdatachannel for loopback")
    async def test_real_rtc_switches_models_and_targets_with_js(self):
        config, server, identity = self.config, self.server, self.identity
        listeners = {}
        for name in MODELS:
            async def probe(cert, model=name):
                self.assertEqual(cert, identity)
                return catalog(model)

            def allow(cert, offer, model=name):
                return permits(POLICY, {identity}, cert, offer) and offer.preferences.model == model

            listener = await listen(**server, authorize=allow, inspect=probe)
            self.addAsyncCleanup(listener.close)
            listeners[name] = listener
            config["deployments"][name] = dict(model=name, port=listener.port)

        routes = destinations(config)
        channels = SelectedConnection(lambda key: Connection(**client_transport(config, routes[key])))
        self.addAsyncCleanup(channels.close)
        device = DevicePolicy.from_config(config)
        for epoch, (target, model) in enumerate(product(("desktop", "window"), MODELS), 1):
            language = "short_js"
            with self.subTest(target=target, model=model):
                async with asyncio.timeout(15):
                    capabilities = await channels.inspect(model, warm=True)
                    self.assertEqual(capabilities.defaults.model, model)
                    self.assertTrue(capabilities.support.accepts("windows", language))
                    grant = replace(GRANT, scope=replace(GRANT.scope, epoch=epoch), audio=False)
                    options = device.select(language)
                    profile = DesktopProfile.for_device(options.platform, target, language,
                                                        timeline=options.timeline)
                    offer = replace(desktop_offer(grant, SCREEN, options, profile=profile),
                                    preferences=capabilities.defaults)
                    client = await channels.connect(model, offer)
                    self.addAsyncCleanup(client.close)
                    accepted, peer = await listeners[model].accept()
                    self.addAsyncCleanup(peer.close)
                    self.assertEqual(accepted, offer)
                    await verify_exchange(self, accepted, options, client, peer)
                    await client.close()
                    await peer.close()


async def verify_exchange(self, accepted, options, client, peer):
    """Exercise the same tool routing, encoding and report path on either TLS transport."""
    grant = accepted.grant
    model = accepted.preferences.model
    language = accepted.device_profile.dialect
    h = assemble(replace(SETTINGS, model=Model[model]),
                 Endpoint.from_offer(accepted, scale="fixed"), grant=grant).harness
    call = fragment("click(80,50)")
    frame = view(10, grant.scope)
    part, = h.actions.routes(call, frame, grant)
    action, = h.actions.plan(part, frame, grant, 0)
    await peer.dispatch(action)
    received = await anext(client.commands())
    self.assertEqual(received, action)
    validate(received, Binding.make(frame.source, SCREEN), options)
    receipt = Receipt(grant.scope, action.action_id, action.generation, "not_sent",
                      None, reason="recording only")
    await client.report(receipt)
    self.assertEqual(await anext(peer.events()), receipt)
    self.assertTrue(client.annotation_reports)
    for state in (AnnotationState(grant.scope, 80, False), AnnotationState(grant.scope, 0, True)):
        await client.report(state)
        self.assertEqual(await anext(peer.events()), state)
