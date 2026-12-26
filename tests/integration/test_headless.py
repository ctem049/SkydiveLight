"""UI-free contract. Synthetic capture, audio, input and network, no real X server."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
from time import perf_counter_ns
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

from tests.windows_input.fakes import BASIC_INPUT
from client.platform import BackendCapabilities
from client.session.headless import HeadlessSelection, run_headless
from client.session.options import SessionCallbacks, SessionPolicy, SessionSettings
from deployment.client import launch_headless
from shared.events import Action, Basis, MediaStatus, Receipt
from shared.protocol.desktop import DesktopCatalog, DesktopProfile, DesktopSupport
from shared.protocol.preferences import Preferences
from tests.server.fakes import GRANT, SCOPE
from tests.server.test_live import until
from .test_platform_backend import Portable
from .test_windows_session import BOUNDS, Connection


class Headless(IsolatedAsyncioTestCase):
    def setUp(self):
        self.grant = replace(GRANT, audio=False, overlay=False)
        self.settings = HeadlessSelection(
            model="QWEN", profile=DesktopProfile("linux", "display", "short_js"),
            options=replace(BASIC_INPUT, platform="linux"), monitors=(BOUNDS,),
            transport="source", manual_priority=True)
        self.catalog = DesktopCatalog(Preferences("QWEN", "en", 1., True, "fixed", 128),
                                      ("thinking",), 256, True, True, False,
                                      DesktopSupport(("linux",), ("short_js",)))
        self.peer = Connection()
        self.channel = AsyncMock(pin_preflight=True)
        self.channel.inspect.return_value = self.catalog
        self.channel.connect.return_value = self.peer
        self.backend = Portable()
        self.backend.describe = lambda options: self.settings.profile
        self.features = {"local_stop", "input", "manual_priority", "audio"}
        self.backend.capabilities = lambda: BackendCapabilities(
            "linux", "x11-fixture", frozenset({"display"}), frozenset(self.features))
        self.callbacks = SessionCallbacks(bind_local=lambda cb: setattr(self, "control", cb))

    async def launch(self, **kwargs):
        return await run_headless(self.grant, self.backend, self.channel, selection=self.settings,
                                  callbacks=self.callbacks, **kwargs)

    def config(self, **overrides):
        return dict(client={"platform": "linux", **overrides}, network={"host": "localhost"})

    async def test_language_reaches_offer_and_honors_locked_catalog(self):
        self.settings = replace(self.settings, language="zh")
        with self.assertRaises(PermissionError):
            await self.launch()
        self.assertFalse(self.backend.opened)
        self.channel.inspect.return_value = replace(self.catalog, editable=("language",))
        task = asyncio.create_task(self.launch())
        self.addCleanup(task.cancel)
        source = self.backend.source
        ref = source.post(1)
        self.assertEqual((await self.peer.peer.video.get()).frame, ref)
        self.assertEqual(self.channel.connect.await_args.args[0].preferences.language, "zh")
        self.control("revoke")
        await asyncio.wait_for(task, 2)

    async def test_no_warmup_still_checks_the_peer(self):
        self.settings = replace(self.settings, warm_check=False)
        self.settings.configured(self.config(warm_check=False))
        with self.assertRaises(ValueError):
            self.settings.configured(self.config(warm_check=True))
        self.peer.commands.send(None)
        await asyncio.wait_for(self.launch(), 2)
        self.channel.inspect.assert_awaited_once_with(warm=False)
        self.channel.close.assert_awaited_once()

    async def test_configured_limits_apply_before_channel_or_device(self):
        for key, value in [("video_retries", -1), ("action_lifetime_s", 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                await self.launch(settings=SessionSettings(**{key: value}))
        self.channel.inspect.assert_not_awaited()
        self.assertEqual(self.channel.close.await_count, 2)
        self.assertFalse(self.backend.opened)

    async def test_bad_typed_override_releases_preflight_without_open_or_inspect(self):
        for key in ("policy", "limits"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                await self.launch(**{key: object()})
        self.channel.inspect.assert_not_awaited()
        self.assertEqual(self.channel.close.await_count, 2)
        self.assertFalse(self.backend.opened)

    def test_grant_cannot_enable_disabled_devices_or_inherit_display_permission(self):
        settings = SessionSettings(audio_enabled=False, persistent_marks=True, frame_age_s=21)
        actual = settings.for_grant(replace(self.grant, audio=True), manual_priority=False,
                                    transport="source")
        self.assertFalse(actual.audio_enabled or actual.persistent_marks or actual.manual_priority)
        self.assertEqual(actual.limits().frame_age_s, 21)

    async def test_configuration_cannot_change_local_approval(self):
        with patch("deployment.client.client_transport") as transport:
            for config in (self.config(preflight=False), self.config(platform="windows"),
                           self.config(expected_model="DEEPSEEK"), self.config(action_protocol="legacy"),
                           self.config(video_retries=-1), self.config(frame_age_s=0),
                           self.config(manual_priority=False), self.config(transport="canvas"),
                           self.config() | {"input": []},
                           self.config() | {"input": {"key_holds": True}},
                           self.config() | {"input": {"tap_ms": 20}}):
                with self.subTest(client=config["client"]), self.assertRaises((ValueError, PermissionError)):
                    await launch_headless(config, self.grant, self.backend, selection=self.settings)
            transport.assert_not_called()
            self.assertFalse(self.backend.opened)

    async def test_named_route_pins_once_and_releases_on_refusal(self):
        config = self.config(deployment="lab")
        config["deployments"] = {"lab": dict(model="QWEN", host="localhost", port=1234, server_name="lab")}
        self.channel.inspect.side_effect = PermissionError("denied")
        with patch("deployment.client.transport", return_value={}), \
                patch("deployment.client.Connection", return_value=self.channel) as factory:
            with self.assertRaisesRegex(PermissionError, "denied"):
                await launch_headless(config, self.grant, self.backend, selection=self.settings)
        factory.assert_called_once_with(server_hostname="lab", pin_preflight=True, model="QWEN")
        self.channel.close.assert_awaited_once()
        self.assertFalse(self.backend.opened)

    async def test_video_input_receipt_and_out_of_band_stop_without_audio(self):
        self.features.remove("audio")
        task = asyncio.create_task(self.launch())
        self.addCleanup(task.cancel)
        source = self.backend.source
        ref = source.post(1)
        self.assertEqual((await self.peer.peer.video.get()).frame, ref)
        self.peer.commands.send(Action("op/1", 0, Basis("turn", 0, ref), "type",
                                       '{"text":"a"}', "begin"))
        self.peer.commands.send(Action("op/1", 0, Basis("turn", 0, ref), "type", "{}", "commit", 1))
        await until(lambda: any(isinstance(r, Receipt) for r in self.peer.reports))
        result, = [r for r in self.peer.reports if isinstance(r, Receipt)]
        self.assertEqual((result.action_id, result.status), ("op/1", "completed"))
        self.control("revoke")
        await asyncio.wait_for(task, 2)
        self.assertEqual(source.audio_runs, 0)
        self.assertTrue(source.closed and self.peer.closed)
        self.channel.inspect.assert_awaited_once_with(warm=True)
        self.channel.connect.assert_awaited_once_with(self.backend.opened[0])
        self.channel.close.assert_awaited_once()
        self.backend.join.assert_called_once()

    async def test_audio_opt_in_waits_for_its_own_ready_and_video_does_not(self):
        self.grant = replace(self.grant, audio=True)
        self.settings = replace(self.settings, profile=DesktopProfile("linux", "display", "short_js"))
        task = asyncio.create_task(self.launch())
        self.addCleanup(task.cancel)
        source = self.backend.source
        source.post(2)
        await self.peer.peer.video.get()
        self.assertEqual(source.audio_runs, 0)
        self.peer.commands.send(MediaStatus(SCOPE, "asr", "ready", 0))
        await until(lambda: source.audio_runs == 1)
        source.sound.send((perf_counter_ns(), b"fixture"))
        self.assertEqual((await self.peer.peer.audio.get()).data, b"fixture")
        self.peer.commands.send(None)
        await asyncio.wait_for(task, 2)
        self.assertTrue(source.closed and self.peer.closed)
        self.assertEqual(self.backend.opened[0].profile.dialect, "short_js")

    async def test_no_device_or_offer_on_mismatch(self):
        original = self.settings
        self.channel.pin_preflight = False
        with self.assertRaises(PermissionError):
            await self.launch()
        self.channel.inspect.assert_not_awaited()
        self.channel.pin_preflight = True
        for wrong in (replace(original, model="DEEPSEEK"),
                      replace(original, monitors=((0, 0, 512, 768),))):
            self.settings = wrong
            with self.assertRaises(PermissionError):
                await self.launch()
        self.settings = original
        self.features.remove("local_stop")
        with self.assertRaisesRegex(PermissionError, "local_stop"):
            await self.launch()
        self.backend.capabilities = lambda: object()
        with self.assertRaisesRegex(TypeError, "capabilities"):
            await self.launch()
        self.channel.connect.assert_not_awaited()
        self.assertFalse(self.backend.opened)
        self.assertEqual(self.channel.close.await_count, 5)

    async def test_no_late_open_after_stalled_preflight(self):
        async def stall(**kwargs):
            await asyncio.Event().wait()
        self.channel.inspect.side_effect = stall
        with self.assertRaises(TimeoutError):
            await self.launch(policy=SessionPolicy(connect_timeout=.01))
        self.channel.close.assert_awaited_once()
        self.channel.connect.assert_not_awaited()
        self.assertFalse(self.backend.opened)

    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("av") and find_spec("cryptography"),
                "requires isolated RTC, PyAV and test certificates")
    async def test_real_rtc_synthetic_linux_profile(self):
        from transport.signaling import TASK_ALPN
        await self.rtc_roundtrip(TASK_ALPN)

    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("av") and find_spec("cryptography"),
                "requires isolated RTC, PyAV and test certificates")
    async def test_real_rtc_suggestions_keep_custom_budget_and_server_rate(self):
        from transport.signaling import TASK_ALPN
        self.catalog = replace(self.catalog, defaults=replace(self.catalog.defaults, hz=2.5),
                               suggested_thinking=(32, 64))
        self.settings = replace(self.settings, preferences=replace(self.catalog.defaults, thinking=77))
        await self.rtc_roundtrip(TASK_ALPN)
        self.assertEqual(self.backend.opened[0].preferences.hz, 2.5)
        self.assertEqual(self.backend.opened[0].preferences.thinking, 77)

    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("av") and find_spec("cryptography"),
                "requires isolated RTC, PyAV and test certificates")
    async def test_configured_transport_and_synthetic_device(self):
        from transport.signaling import TASK_ALPN
        await self.rtc_roundtrip(TASK_ALPN, configured=True)

    async def rtc_roundtrip(self, protocol, *, configured=False):
        from client.media.av import AvEncoder, BgraFrame
        from transport import Connection as Channel, RtcConfig, listen
        from server.media.av import VideoDecoder
        from server.observation.display import Display
        from tests.rtc.credentials import contexts

        client, server, identity, folder = contexts(self)
        for tls in (client, server):
            tls.set_alpn_protocols([protocol])
        config = RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1", timeout=6)

        async def inspect(cert):
            self.assertEqual(cert, identity)
            return self.catalog

        def authorize(cert, offer):
            return (cert == identity and offer.grant == self.grant
                    and offer.device_profile == self.settings.profile)

        listener = await listen(host="127.0.0.1", port=0, tls=server, config=config,
                                authorize=authorize, inspect=inspect)
        self.addAsyncCleanup(listener.close)
        if configured:
            from client.platform.native import native_desktop
            from .test_platform_backend import NativeFixture
            hardware = NativeFixture()

            def open_device(offer, options, limits):
                self.assertEqual(limits.frame_age_s, 10)
                self.backend.opened.append(offer)
                return native_desktop(offer, options, limits, capture=lambda fps: self.backend.source,
                                      controls=self.backend.controls, device=hardware)

            self.backend.open = open_device
            spec = self.config(expected_model="QWEN", frame_age_s=10)
            spec["network"] = dict(host="127.0.0.1", port=listener.port, server_name="localhost",
                                   ca=folder / "ca.pem", certificate=folder / "client", key=folder / "client")
            spec["rtc"] = dict(library=os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1",
                               timeout=6)
            launch = launch_headless(spec, self.grant, self.backend, selection=self.settings,
                                     callbacks=self.callbacks)
        else:
            original = self.backend.open
            self.backend.open = lambda *args: replace(original(*args), encoder=AvEncoder())
            self.channel = Channel(host="127.0.0.1", port=listener.port, tls=client,
                                   server_hostname="localhost", config=config, pin_preflight=True)
            launch = self.launch()
        task = asyncio.create_task(launch)
        try:
            async with asyncio.timeout(10):
                offer, link = await listener.accept()
                self.addAsyncCleanup(link.close)
                self.assertEqual(offer, self.backend.opened[0])
                candidates = link.selected_pair()
                self.assertEqual(len(candidates), 2)
                self.assertTrue(all("127.0.0.1" in s and "UDP" in s for s in candidates))
                ref = self.backend.source.post(3, BgraFrame(b"\x28\x40\x70\xff" * (512*768), BOUNDS))
                video = await anext(link.video())
                self.assertEqual(video.frame, ref)
                rgb = await VideoDecoder(offer.grant, Display(offer.monitors, "fixed"))(video)
                self.assertEqual(rgb.seq, ref.seq)
                await link.dispatch(Action("op/1", 0, Basis("request", 0, video.frame), "type",
                                           '{"text":"a"}', "begin"))
                await link.dispatch(Action("op/1", 0, Basis("request", 0, video.frame), "type",
                                           "{}", "commit", 1))
                async for event in link.events():
                    if isinstance(event, Receipt):
                        self.assertEqual((event.action_id, event.status), ("op/1", "completed"))
                        break
                else:
                    self.fail("RTC closed without a device result")
                if configured:
                    self.assertEqual(hardware.events, [("text", "a")])
                self.control("revoke")
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(self.backend.source.closed)
        self.assertEqual(self.backend.source.audio_runs, 0)
