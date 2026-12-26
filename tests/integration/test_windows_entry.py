"""Check the actual composition entry without opening a Windows device."""
import asyncio
from contextlib import nullcontext
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.platform import native
from client.platform.windows import session as win
from deployment import client as desktop
from deployment.live import Endpoint
from shared.protocol.desktop import DesktopOffer
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from shared.wire import decode, encode
from tests.integration.test_windows_session import BOUNDS, GRANT, OPTIONS, Connection, Source, Switch
from tests.windows_input.fakes import Device
from .test_combinations import catalog


class WindowsEntryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source, self.link = Source(), Connection()
        self.source.join = Mock(return_value=True)
        self.capture = self.enterContext(patch.object(win, "WindowsCapture", return_value=self.source))
        device = Device()
        device.cleanup_failed = False
        device.bind_submit = Mock()
        device.observe_injected = Mock()
        device.cleanup_up = device.up
        self.device = self.enterContext(patch.object(win, "WindowsDevice", return_value=device))
        self.enterContext(patch.object(win, "current_rect", return_value=BOUNDS))
        self.controls = self.enterContext(patch.object(
            win, "WindowsControls", side_effect=lambda emit, manual_priority, on_injected=None, refresh_keyboard=None: Switch(emit)))
        self.offers = []

    async def accept(self, offer):
        self.offers.append(offer)
        self.link.commands.send(None)
        return self.link

    async def test_authorized_endpoint_is_local_and_offer_matches_executor(self):
        target = win.Window(333333)
        async with asyncio.timeout(3):
            await win.run_windows(GRANT, target, opener=self.accept, options=OPTIONS,
                                  show=lambda _: None, endpoint_id="local-id",
                                  manual_priority=False, paste_read_ms=90)
        self.assertEqual(self.capture.call_args.kwargs["endpoint_id"], "local-id")
        self.assertEqual(self.device.call_args.kwargs["hwnd"], target.hwnd)
        hook = self.device.return_value.bind_submit
        hook.assert_called_once()
        self.assertTrue(callable(hook.call_args.args[0]))
        self.assertEqual(self.device.call_args.kwargs["paste_read_ms"], 90)
        self.assertFalse(self.controls.call_args.kwargs["manual_priority"])
        self.assertIs(self.controls.call_args.kwargs["on_injected"], self.device.return_value.observe_injected)
        self.assertIs(self.controls.call_args.kwargs["refresh_keyboard"],
                      self.device.call_args.kwargs["refresh_keyboard"])
        offer, = self.offers
        self.assertNotIn("local-id", repr(offer))
        self.assertNotIn("333333", repr(offer))
        self.assertEqual(offer.monitors, (BOUNDS,))
        self.assertEqual((offer.profile.platform, offer.profile.target, offer.profile.dialect),
                         ("windows", "window", "short_js"))
        self.assertFalse(offer.manual_priority)
        self.assertTrue(Endpoint.from_offer(offer, scale="1/2").actions.mouse_holds)
        self.assertTrue(self.source.closed and self.link.closed)
        self.source.join.assert_called_once()


    async def test_invalid_local_authorization_fails_before_devices_or_connection(self):
        for grant, target, error in (
            (replace(GRANT, audio=False), win.Window(33), PermissionError),
            (GRANT, None, ValueError),
            (replace(GRANT, video=False, input=False), win.Window(33), ValueError),
        ):
            with self.subTest(grant=grant), self.assertRaises(error):
                await win.run_windows(grant, target, opener=self.accept, options=OPTIONS,
                                      show=lambda _: None, endpoint_id="local-id")
        self.capture.assert_not_called()
        self.device.assert_not_called()
        self.controls.assert_not_called()
        self.assertEqual(self.offers, [])

    async def test_refused_connection_never_starts_media_or_execution(self):
        async def refused(_):
            raise PermissionError("peer rejected")

        with self.assertRaisesRegex(PermissionError, "peer rejected"):
            await win.run_windows(GRANT, win.Window(33), opener=refused, options=OPTIONS,
                                  show=lambda _: None)
        self.assertTrue(self.source.closed)
        self.source.join.assert_called_once()
        self.assertEqual((self.source.video_runs, self.source.audio_runs), (0, 0))
        self.assertFalse(self.device.return_value.events)

    async def test_explicit_settings_preserve_monitor_scope(self):
        settings = win.WindowsSettings(mapping="paired", manual_priority=False,
                                       video_retries=0, frame_age_s=45)
        await win.run_windows(GRANT, win.Monitor(444), options=OPTIONS, opener=self.accept,
                              settings=settings, show=lambda _: None)
        offer = decode(encode(self.offers[0]))
        self.assertIsInstance(offer, DesktopOffer)
        self.assertEqual((offer.profile.target, offer.profile.dialect), ("display", "short_js"))
        self.assertEqual(self.device.call_args.kwargs["monitor"], BOUNDS)
        self.assertFalse(self.controls.call_args.kwargs["manual_priority"])

    async def test_local_stop_during_encoder_prepare_prevents_both_sources(self):
        state = []

        def bind(callback):
            state.append(callback)

        async def preparing():
            self.assertEqual((self.source.audio_runs, self.source.video_runs), (0, 0))
            state[0]("revoke")
            await asyncio.Event().wait()  # cleanup must not depend on startup returning

        async def active(offer):
            return self.link

        with patch.object(native.SessionEncoder, "prepare", side_effect=preparing) as prepare:
            async with asyncio.timeout(2):
                await win.run_windows(GRANT, win.Window(33), opener=active, options=OPTIONS,
                                      show=lambda _: None, bind_local=bind)
        prepare.assert_awaited_once()
        self.assertEqual((self.source.audio_runs, self.source.video_runs), (0, 0))
        self.assertTrue(self.source.closed and self.link.closed)

    async def test_eof_already_queued_prevents_encoder_preparation(self):
        with patch.object(native.SessionEncoder, "prepare") as prepare:
            await win.run_windows(GRANT, win.Window(33), opener=self.accept, options=OPTIONS,
                                  show=lambda _: None)
        prepare.assert_not_called()
        self.assertTrue(self.source.closed and self.link.closed)

    async def test_audio_only_never_opens_video_codec(self):
        grant = replace(GRANT, video=False, input=False, overlay=False)
        with patch.object(native.SessionEncoder, "prepare") as prepare:
            await win.run_windows(grant, None, opener=self.accept, options=OPTIONS)
        prepare.assert_not_called()

    async def test_default_desktop_uses_ordered_js(self):
        with patch.object(win, "monitor_rects", return_value=(BOUNDS,)):
            await win.run_windows(GRANT, win.FullDesktop(), options=OPTIONS, opener=self.accept,
                                  show=lambda _: None)
        self.assertEqual(decode(encode(self.offers[0])).profile.dialect, "short_js")

    def configured_panel(self, *, target="window", inputs=None, **client):
        directory = self.enterContext(TemporaryDirectory())
        config = dict(network=dict(server_name="test"), input=inputs or {},
                      client=dict(target=target, hwnd=33, preferences_path=directory, **client))
        self.initial_config = config
        loop = asyncio.get_running_loop()
        with patch("client.app.desktop_worker", return_value=nullcontext(loop)), \
                patch.object(desktop, "transport", return_value={}), patch("client.app.run_panel") as panel:
            desktop.launch(config)
        prefs = panel.call_args.kwargs["settings"]
        prefs.load(DesktopCatalog(Preferences("QWEN", "zh", 1., True, "fixed", 128),
                           (), 128, False, True, False, DesktopSupport(("windows",), ("short_js",))))
        return panel.call_args.args[0], prefs

    async def test_direct_mic_is_deferred_and_rechecked_before_backend(self):
        from client.app import SessionView
        from client.platform.windows.capture import Microphone
        from client.platform.windows.devices import WindowsDevices

        mic = Microphone("one", "Synthetic", True)
        config = dict(network=dict(server_name="test"), input={"game_mode": False},
                      client=dict(target="window", hwnd=33, preflight=False, microphone="one"))
        with patch("client.app.desktop_worker", return_value=nullcontext(asyncio.get_running_loop())), \
                patch.object(desktop, "transport", return_value={}), patch("client.app.run_panel") as panel, \
                patch("client.platform.windows.capture.device.worker_microphones", side_effect=AssertionError), \
                patch("client.platform.windows.devices.worker_microphones", return_value=(mic,)) as query, \
                patch.object(WindowsDevices, "backend", autospec=True,
                             side_effect=WindowsDevices.backend) as backend, \
                patch("client.session.device.run_plan"):
            desktop.launch(config)
            query.assert_not_called()
            self.assertFalse(panel.call_args.kwargs["direct_game"])
            picker = panel.call_args.kwargs["direct_audio"]
            self.assertIsNone(panel.call_args.kwargs["microphone_name"])
            name, launch = picker.bind((mic,))
            self.assertEqual(name, mic.name)
            self.assertIsNone(picker.bind((replace(mic, endpoint_id="other"),))[0])
            query.return_value = (replace(mic, name="Changed"),)
            with self.assertRaises(PermissionError):
                await launch(GRANT, SessionView(GRANT))
            backend.assert_not_called()
            query.return_value = (mic,)
            await launch(GRANT, SessionView(GRANT))
            self.assertIs(backend.call_args.args[-1], mic)

    async def test_timeout_during_authorization_never_opens_device(self):
        from concurrent.futures import Future
        from client.app import SessionView
        from client.platform.windows.capture import Microphone
        from client.platform.windows.devices import WindowsDevices

        job = Future()
        job.set_running_or_notify_cancel()
        mic = Microphone("one", "Test", True)
        with patch("client.app._microphones.enumerate_async", return_value=job), \
                patch("client.app._microphones.DISCOVERY_TIMEOUT", .01, create=True), \
                patch.object(WindowsDevices, "backend", side_effect=AssertionError) as backend:
            start, prefs = self.configured_panel(microphone="default")
            prefs.apply_devices((mic,))
            prefs.load(replace(prefs.catalog, audio=True))
            view = SessionView(GRANT, selection=prefs.validate())
            with self.assertRaisesRegex(TimeoutError, "microphone"):
                await asyncio.wait_for(start(GRANT, view), .5)
            job.set_result((mic,))
            await asyncio.sleep(0)
            backend.assert_not_called()

    async def test_picker_identity_checked_again_and_real_revoke_hook_can_bind(self):
        from client.app import SessionView
        from client.platform.windows.capture import Microphone
        from client.platform.windows.devices import WindowsDevices

        mic = Microphone("one", "Test", True)
        with patch("client.platform.windows.devices.worker_microphones") as query, \
                patch.object(WindowsDevices, "backend", autospec=True,
                             side_effect=WindowsDevices.backend) as backend, \
                patch("client.session.device.run_plan") as run:
            start, prefs = self.configured_panel(microphone="default")
            prefs.apply_devices((mic,))
            prefs.load(replace(prefs.catalog, audio=True))
            view = SessionView(GRANT, selection=prefs.validate())
            query.return_value = (replace(mic, name="Renamed"),)
            with self.assertRaises(PermissionError):
                await start(GRANT, view)
            backend.assert_not_called()
            query.return_value = (mic,)
            await start(GRANT, view)
            backend.assert_called_once()
            stop = Mock()
            run.await_args.kwargs["callbacks"].bind_local(stop)
            view.stop()
            stop.assert_called_once_with("revoke")

    async def test_cancel_during_driver_recheck_cannot_open_any_devices(self):
        from threading import Event, current_thread
        from client.app import SessionView
        from client.platform.windows.capture import Microphone
        from client.platform.windows.devices import WindowsDevices

        mic = Microphone("one", "Test", True)
        loop = asyncio.get_running_loop()
        entered, release, finished = asyncio.Event(), Event(), Event()

        def blocked(**kwargs):
            self.assertTrue(current_thread().daemon)
            loop.call_soon_threadsafe(entered.set)
            try:
                release.wait(5)
                return (mic,)
            finally:
                finished.set()

        with patch("client.platform.windows.capture.device.worker_microphones", side_effect=AssertionError), \
                patch("client.platform.windows.devices.worker_microphones", side_effect=blocked) as query, \
                patch.object(WindowsDevices, "backend", side_effect=AssertionError) as backend:
            start, prefs = self.configured_panel(microphone="default")
            query.assert_not_called()
            prefs.apply_devices((mic,))
            prefs.load(replace(prefs.catalog, audio=True))
            view = SessionView(GRANT, selection=prefs.validate())
            view.launch(start, loop=loop)
            try:
                await asyncio.wait_for(entered.wait(), 1)
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    prefs.list_devices()
                view.stop()
                async with asyncio.timeout(1):
                    while not view.snapshot().done:
                        await asyncio.sleep(.005)
                self.assertTrue(view.snapshot().done)
                self.assertEqual(view.snapshot().error, "")
                self.assertFalse(finished.is_set())
                query.assert_called_once()
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(finished.wait, 1))
            backend.assert_not_called()

    async def test_public_selection_reaches_windows_executor_and_wire(self):
        from client.app import SessionView
        from tests.integration.test_public_desktop import CAT
        with patch.object(win, "monitor_rects", return_value=(BOUNDS,)):
            start, prefs = self.configured_panel(target="desktop", action_protocol="short_js",
                                                  mapping="scan", manual_priority=True)
            prefs.load(CAT)
            grant = replace(GRANT, audio=False, overlay=False, input=True)
            view = SessionView(grant, selection=prefs.validate())
            with patch.object(desktop, "connect", side_effect=PermissionError("synthetic stop")) as connect, \
                    patch.object(win, "precision_waiter", return_value=None), \
                    patch.object(native, "InputExecutor", wraps=native.InputExecutor) as executor:
                with self.assertRaisesRegex(PermissionError, "synthetic stop"):
                    await start(grant, view)
            offer = decode(encode(connect.await_args.args[0]))
            self.assertEqual(offer.profile.dialect, "short_js")
            self.assertEqual(offer.transport, "canvas")
            self.assertTrue(offer.manual_priority)
            self.assertEqual(offer.preferences, CAT.defaults)
            self.assertEqual(self.device.call_args.kwargs["mapping"], "scan")
            self.assertTrue(self.controls.call_args.kwargs["manual_priority"])
            opts = executor.native.call_args.kwargs["options"]
            self.assertTrue(opts.game_mode and opts.type_paste)

    async def test_panel_protocol_drives_executor_and_offer_without_retrying_refusal(self):
        start, prefs = self.configured_panel()
        self.assertEqual(prefs.local.action_protocol, "short_js")
        grant = replace(GRANT, audio=False, overlay=False, input=False)
        with patch.object(desktop, "connect", side_effect=PermissionError("refused")) as connect, \
                patch.object(win, "precision_waiter", return_value=None), \
                patch.object(native, "InputExecutor", wraps=native.InputExecutor) as executor:
            with self.assertRaisesRegex(PermissionError, "refused"):
                await start(grant, Mock(selection=prefs.validate()))
            connect.assert_awaited_once()
            offer = decode(encode(connect.await_args.args[0]))
            self.assertTrue(executor.native.call_args.kwargs["options"].timeline)
        self.assertIsInstance(offer, DesktopOffer)
        self.assertEqual((offer.profile.target, offer.profile.dialect, offer.profile.timeline),
                         ("window", "short_js", True))
        self.assertEqual((offer.grant, offer.transport), (grant, "source"))
        self.assertEqual(self.device.call_args.kwargs["hwnd"], 33)
        self.assertEqual(prefs.local.action_protocol, "short_js")
        self.assertTrue(self.source.closed)
        self.assertEqual((self.source.video_runs, self.source.audio_runs), (0, 0))
        self.assertFalse(self.device.return_value.events)

    async def test_js_cannot_be_switched_to_retired_protocol(self):
        self.enterContext(patch.object(win, "monitor_rects", return_value=(BOUNDS,)))
        start, prefs = self.configured_panel(target="desktop", inputs={"timeline": True})
        with self.assertRaises(PermissionError):
            prefs.save(action_protocol="legacy")
        grant = replace(GRANT, audio=False, overlay=False)
        self.link.commands.send(None)
        with patch.object(desktop, "connect", return_value=self.link) as connect, \
                patch.object(win, "precision_waiter", return_value=None), \
                patch.object(native, "InputExecutor", wraps=native.InputExecutor) as executor:
            await start(grant, Mock(selection=prefs.validate()))
            self.assertTrue(executor.native.call_args.kwargs["options"].timeline)
        offer = decode(encode(connect.await_args.args[0]))
        self.assertEqual(offer.profile.dialect, "short_js")
        self.assertEqual((offer.transport, offer.grant), ("canvas", grant))

    def test_config_flags_cannot_disable_preflight_or_enable_approval_by_coercion(self):
        for field in ("preflight", "allow_overlay", "persistent_marks"):
            for value in (0, "false", None):
                with self.subTest(flag=field, value=value), self.assertRaisesRegex(ValueError, field):
                    desktop.client_options({"client": {field: value}})

    async def test_mutated_config_does_not_disable_preflight_after_panel_creation(self):
        start, _ = self.configured_panel()
        self.initial_config["client"]["preflight"] = False
        with self.assertRaisesRegex(PermissionError, "missing checked"):
            await start(replace(GRANT, audio=False, overlay=False), Mock(selection=None))
        self.capture.assert_not_called()
        self.device.assert_not_called()

    async def test_adapter_cannot_widen_target_or_change_approved_language(self):
        from shared.protocol.desktop import DesktopProfile
        start, prefs = self.configured_panel(inputs={"timeline": False})
        grant = replace(GRANT, audio=False, overlay=False)
        for kind, dialect in (("desktop", "short_js"), ("display", "short_js")):
            profile = DesktopProfile("windows", kind, dialect)
            with self.subTest(kind=kind), patch.object(win.WindowsBackend, "describe", return_value=profile), \
                    patch.object(win.WindowsBackend, "open", side_effect=AssertionError("opened")):
                with self.assertRaisesRegex(PermissionError, "profile changed"):
                    await start(grant, Mock(selection=prefs.validate()))
        self.capture.assert_not_called()
        self.device.assert_not_called()

    async def test_changed_display_layout_rejected_before_device_open(self):
        with patch.object(win, "monitor_rects", return_value=(BOUNDS,)) as layout:
            start, prefs = self.configured_panel(target="desktop")
            selection = prefs.validate()
            layout.return_value = ((0, 0, 1280, 720), (1280, 0, 2560, 720))
            with self.assertRaisesRegex(PermissionError, "layout changed"):
                await start(replace(GRANT, audio=False, overlay=False), Mock(selection=selection))
        self.capture.assert_not_called()
        self.device.assert_not_called()

    async def test_worker_uses_checked_snapshot_not_mutable_panel(self):
        start, prefs = self.configured_panel(mapping="vk")
        selection = prefs.validate()
        with self.assertRaises(PermissionError):
            prefs.save(mapping="scan")
        prefs.local = replace(prefs.local, mapping="scan")
        prefs.refresh()
        self.link.commands.send(None)
        with patch.object(desktop, "connect", return_value=self.link) as connect, \
                patch.object(win, "precision_waiter", return_value=None):
            await start(replace(GRANT, audio=False, overlay=False), Mock(selection=selection))
        offer = decode(encode(connect.await_args.args[0]))
        self.assertEqual(offer.profile.dialect, "short_js")
        self.assertEqual(self.device.call_args.kwargs["mapping"], "vk")
        self.assertEqual(offer.preferences, selection.selected)

    async def test_short_js_respects_explicit_timeline_disable(self):
        start, prefs = self.configured_panel(inputs={"timeline": False})
        self.link.commands.send(None)
        with patch.object(desktop, "connect", return_value=self.link) as connect, \
                patch.object(win, "precision_waiter", side_effect=AssertionError):
            await start(replace(GRANT, audio=False, overlay=False), Mock(selection=prefs.validate()))
        offer = decode(encode(connect.await_args.args[0]))
        self.assertEqual((offer.profile.dialect, offer.profile.timeline), ("short_js", False))

    async def test_next_grant_reuses_system_without_reusing_rights(self):
        start, prefs = self.configured_panel()
        for epoch in (1, 2):
            system = "short_js"
            grant = replace(GRANT, scope=replace(GRANT.scope, epoch=epoch),
                            audio=False, overlay=False, input=epoch == 1)
            source, link = Source(grant.scope), Connection()
            source.join = Mock(return_value=True)
            self.capture.return_value = source
            link.commands.send(None)
            with patch.object(desktop, "connect", return_value=link) as connect, \
                    patch.object(win, "precision_waiter", return_value=None):
                await start(grant, Mock(selection=prefs.validate()))
            offer = decode(encode(connect.await_args.args[0]))
            self.assertEqual((offer.profile.target, offer.profile.dialect, offer.profile.timeline),
                             ("window", system, system == "short_js"))
            self.assertEqual(offer.grant, grant)
            self.assertTrue(source.closed and link.closed)

    async def test_named_panel_uses_only_verified_model_and_current_local_actions(self):
        config = dict(network=dict(host="localhost", server_name="localhost"),
                      client=dict(target="window", hwnd=33, deployment="a",
                                  preferences_path=self.enterContext(TemporaryDirectory())),
                      deployments=dict(a=dict(model="QWEN", port=11),
                                       b=dict(model="DEEPSEEK", port=12)))
        self.enterContext(patch("client.app.desktop_worker",
                                return_value=nullcontext(asyncio.get_running_loop())))
        self.enterContext(patch.object(desktop, "transport", side_effect=lambda cfg, client: cfg["network"]))
        self.enterContext(patch("client.media.av.AvEncoder.probe", new_callable=AsyncMock))
        self.enterContext(patch.object(win, "precision_waiter", return_value=None))
        opened = []
        def factory(**kwargs):
            channel = AsyncMock()
            channel.inspect.return_value = catalog("QWEN" if kwargs["port"] == 11 else "DEEPSEEK")
            opened.append((kwargs["port"], channel))
            return channel
        self.enterContext(patch.object(desktop, "Connection", side_effect=factory))
        panel = self.enterContext(patch("client.app.run_panel"))
        desktop.launch(config)
        start, prefs = panel.call_args.args[0], panel.call_args.kwargs["settings"]
        for epoch, (route, model, system) in enumerate([
            ("a", "QWEN", "short_js"), ("b", "DEEPSEEK", "short_js"),
            ("b", "DEEPSEEK", "short_js"), ("a", "QWEN", "short_js")
        ], 1):
            grant = replace(GRANT, scope=replace(GRANT.scope, epoch=epoch), audio=False, overlay=False)
            if prefs.deployment != route:
                prefs.switch(route)
                with self.assertRaises(PermissionError):
                    prefs.validate()
                with self.assertRaises(PermissionError):
                    await start(grant, Mock(selection=None))
            prefs.load(await prefs.inspect())
            self.assertEqual(prefs.local.action_protocol, system)
            source, link = Source(grant.scope), Connection()
            source.join = Mock(return_value=True)
            self.capture.return_value = source
            link.commands.send(None)
            channel = opened[-1][1]
            channel.connect.return_value = link
            await start(grant, Mock(selection=prefs.validate()))
            actual = decode(encode(channel.connect.await_args.args[0]))
            self.assertEqual((actual.preferences.model, actual.profile.dialect), (model, system))
            self.assertEqual(actual.profile.timeline, system == "short_js")
            self.assertEqual(actual.grant, grant)
            self.assertTrue(source.closed and link.closed)
        self.assertEqual([port for port, _ in opened], [11, 12, 11])
        self.assertEqual([c.connect.await_count for _, c in opened], [1, 2, 1])
        self.assertEqual([c.close.await_count for _, c in opened], [1, 1, 0])

    def test_explicit_timeline_without_timed_keys_is_refused_before_start(self):
        with self.assertRaisesRegex(ValueError, "timeline requires"):
            desktop.client_options(dict(client=dict(action_protocol="short_js"),
                                        input=dict(timed_keys=False, key_holds=False,
                                                   mouse_holds=False, timeline=True)))

    def test_portable_and_windows_share_frame_age_and_policy(self):
        from client.session.options import SessionSettings
        self.assertEqual(SessionSettings().limits().frame_age_s, 60)
        self.assertEqual(win.WindowsSettings().limits().frame_age_s, 60)
        self.assertEqual(win.WindowsSettings().policy(), SessionSettings().policy())

    async def test_invalid_policy_fails_before_hardware(self):
        for key, value in (("frame_age_s", 0), ("action_lifetime_s", 0),
                           ("video_retries", -1), ("audio_max_age_ms", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                await win.run_windows(GRANT, win.Window(99), options=OPTIONS, opener=self.accept,
                                      settings=win.WindowsSettings(**{key: value}), show=lambda _: None)
        self.capture.assert_not_called()
        self.device.assert_not_called()
        self.assertEqual(self.offers, [])
