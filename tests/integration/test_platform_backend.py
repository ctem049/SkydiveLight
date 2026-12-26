"""Exercise the neutral platform contract without starting a native device."""
import asyncio
from dataclasses import asdict, dataclass, fields, replace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tests.windows_input.fakes import BASIC_INPUT
from client.input import InputExecutor, InputLimits, InputOptions
from client.input.geometry import DisplayMap
from client.media.av import AvEncoder, SessionEncoder
from client.platform.native import native_desktop
from client.session.offer import desktop_offer
from client.platform import Desktop
from client.session.device import run_device
from client.session.options import SessionPolicy, SessionSettings
from shared.events import Action, Basis, Receipt
from shared.protocol.desktop import DesktopProfile
from tests.windows_input.fakes import Device
from .test_windows_session import BOUNDS, GRANT, Connection, Passthrough, Source, Switch


class Portable:
    def __init__(self):
        self.source = Source()
        self.controls = Switch
        self.join = Mock(return_value=True)
        self.opened = []

    def capabilities(self):
        from client.platform.capabilities import BackendCapabilities, _FEATURES
        profile = self.describe(None)
        return BackendCapabilities(profile.platform, "synthetic", frozenset({profile.target}),
                                   _FEATURES - {"clear_queue"})

    def describe(self, options):
        return DesktopProfile.for_device("macos", "display", None, timeline=False)

    def layout(self):
        return (BOUNDS,)

    def open(self, offer, options, limits):
        self.opened.append(offer)
        device = InputExecutor(offer.grant, Device(), options=options, limits=limits)
        self.closed = AsyncMock(wraps=device.aclose)
        device.aclose = self.closed
        return Desktop(self.source, Passthrough(), device, self.controls, join=self.join)


class RegisteredApplication(unittest.TestCase):
    def test_local_mac_binding_through_panel_offer_frame_action_and_revocation(self):
        self._roundtrip(custom_options=False)

    def test_hardware_only_binding_and_custom_field_survive_real_gui_assembly(self):
        self._roundtrip(custom_options=True)

    def test_malformed_budget_or_missing_mic_stops_before_ui_or_network(self):
        from client.application import DesktopApplication
        from deployment.client import launch
        from types import SimpleNamespace
        panel = Mock()
        devices = SimpleNamespace()
        app = DesktopApplication("macos", lambda *_: devices, panel)
        with patch("deployment.client.Connection") as channel:
            for field, value, error in (("microphone", "default", TypeError),
                                        ("frame_age_s", 0, ValueError),
                                        ("video_retries", -1, ValueError)):
                config = {"client": {"platform": "macos", field: value},
                          "network": {"host": "localhost", "port": 1234}}
                with self.subTest(field=field), self.assertRaises(error):
                    launch(config, applications=(app,))
            panel.assert_not_called()
            channel.assert_not_called()

    def test_invalid_budgets_fail_before_building_even_a_local_device_factory(self):
        from client.application import DesktopApplication
        from deployment.client import launch
        factory, panel = Mock(), Mock()
        binding = DesktopApplication("macos", factory, panel)
        for key, value in (("frame_age_s", True), ("action_lifetime_s", -2),
                           ("audio_max_age_ms", float("inf")), ("video_retries", False)):
            cfg = dict(client=dict(platform="macos", target="display", **{key: value}),
                       network=dict(host="localhost", port=1234))
            with self.subTest(key=key), self.assertRaises(ValueError):
                launch(cfg, application=binding)
        factory.assert_not_called()
        panel.assert_not_called()

    def test_offline_options_reject_the_same_file_budgets_as_launch(self):
        from deployment.client import client_options
        for platform in ("windows", "macos"):
            for key, value in (("frame_age_s", True), ("action_lifetime_s", -2),
                               ("audio_max_age_ms", float("inf")), ("video_retries", False)):
                with self.subTest(platform=platform, key=key), self.assertRaises(ValueError):
                    client_options({"client": {"platform": platform, key: value}})

    def test_launch_defaults_are_shared_without_changing_the_callers_config(self):
        from deployment.client import _snapshot
        flags = dict(preflight=True, persistent_marks=False, allow_overlay=True)
        raw = {"client": {}, "input": {"extra_keys": ["key"]}, "network": {"host": "localhost"}}
        self.assertEqual(_snapshot(raw)["client"], flags)
        self.assertEqual(raw["client"], {})
        raw["client"] = {k: not v for k, v in flags.items()}
        chosen = _snapshot(raw)
        self.assertEqual(chosen["client"], raw["client"])
        raw["client"]["allow_overlay"] = True
        raw["network"]["host"] = "other"
        raw["input"]["extra_keys"].clear()
        self.assertFalse(chosen["client"]["allow_overlay"])
        self.assertEqual(chosen["network"]["host"], "localhost")
        self.assertEqual(chosen["input"]["extra_keys"], ["key"])

    def test_each_click_binds_fresh_rights_to_the_same_validated_limits(self):
        from client.app import SessionView
        from client.application import DesktopApplication
        from deployment.client import launch
        from types import SimpleNamespace

        compiled = []

        class Counted(SessionSettings):
            def resolve(self, **kwargs):
                result = super().resolve(**kwargs)
                compiled.append(result)
                return result

        config = dict(client=dict(platform="macos", target="display", preflight=False,
                                  persistent_marks=True, allow_overlay=True, frame_age_s=18),
                      network=dict(host="localhost", port=1234))
        devices = SimpleNamespace(labels=("Display", "Display"), target=object(),
                                  full_desktop=False, backend=Mock(return_value=Portable()))
        grants = [replace(GRANT, audio=False, overlay=True),
                  replace(GRANT, audio=False, overlay=False, input=False,
                          scope=replace(GRANT.scope, epoch=GRANT.scope.epoch + 1))]

        def panel(start, **kwargs):
            self.assertTrue(kwargs["persistent_marks"])
            config["client"]["frame_age_s"] = 99
            for grant in grants:
                asyncio.run(start(grant, SessionView(grant)))

        app = DesktopApplication("macos", lambda *_: devices, panel, settings=Counted)
        with patch("deployment.client.transport", return_value={}), patch("client.session.device.run_plan") as run:
            launch(config, application=app)
        self.assertEqual(len(compiled), 1)
        self.assertEqual([c.args[0] for c in run.await_args_list], grants)
        first, second = run.await_args_list
        a, b = first.args[2], second.args[2]
        self.assertIsNot(a, b)
        self.assertIs(a.limits, b.limits)
        self.assertIs(a.policy, b.policy)
        self.assertEqual(a.limits.frame_age_s, 18)
        self.assertTrue(a.persistent_marks)
        self.assertFalse(b.persistent_marks)
        self.assertIsNotNone(first.kwargs["callbacks"].show)
        self.assertIsNone(second.kwargs["callbacks"].show)
        self.assertNotIn("remember_permissions", config["client"])

    def test_checked_gui_and_headless_are_equivalent_for_the_same_confirmed_desktop(self):
        from client.app import SessionView
        from client.session.headless import HeadlessSelection
        from deployment.client import DesktopApplication, launch, launch_headless
        from tempfile import TemporaryDirectory
        from .test_combinations import catalog

        grant = replace(GRANT, audio=False, overlay=False)
        for language in ("short_js",):
            with self.subTest(language=language), TemporaryDirectory() as directory:
                backend = Portable()
                devices = Mock(labels=("Display", "Display"), full_desktop=False,
                               layout=backend.layout, probe=AsyncMock(), target=object())
                del devices.initial_microphone, devices.microphones
                devices.backend.return_value = backend
                channels = [AsyncMock(pin_preflight=True) for _ in range(2)]
                for channel in channels:
                    channel.inspect.return_value = catalog("QWEN")
                config = dict(client=dict(platform="macos", target="display", language="en",
                                          expected_model="QWEN", preferences_path=directory,
                                          manual_priority=False, frame_age_s=17, video_retries=1,
                                          action_protocol=language),
                              network=dict(host="localhost", port=1234))

                def panel(start, *, settings, **kwargs):
                    def wait(coro):
                        return asyncio.run_coroutine_threadsafe(coro, settings.loop).result(5)
                    settings.load(wait(settings.inspect()))
                    wait(start(grant, SessionView(grant, selection=settings.validate())))

                app = DesktopApplication("macos", lambda *_: devices, panel)
                with patch("deployment.client.transport", return_value={}), \
                        patch("deployment.client.Connection", side_effect=channels) as factory, \
                        patch("client.session.device.run_plan") as run:
                    launch(config, application=app)
                    first = run.await_args
                    profile, layout = first.kwargs["confirmed_target"]
                    headless = HeadlessSelection(model="QWEN", profile=profile, monitors=layout,
                                                 options=first.args[2].options, manual_priority=False, transport=first.args[2].transport,
                                                 preferences=first.kwargs["preferences"])
                    asyncio.run(launch_headless(config, grant, backend, selection=headless))
                self.assertEqual(run.await_count, 2)
                second = run.await_args
                self.assertEqual(first.args, second.args)
                self.assertIsNot(first.args[2], second.args[2])
                for key in ("catalog", "preferences", "confirmed_target"):
                    self.assertEqual(first.kwargs[key], second.kwargs[key])
                self.assertEqual(first.args[2].limits.frame_age_s, 17)
                self.assertEqual(first.args[2].options.timeline, language == "short_js")
                self.assertTrue(factory.call_args_list[-1].kwargs["pin_preflight"])
                for channel in channels:
                    channel.inspect.assert_awaited_once()
                    channel.close.assert_awaited_once()

    def test_mismatched_catalog_or_missing_layout_is_rejected_before_factory_or_plan(self):
        from client.app import SessionView
        from client.app.preferences import SessionSelection
        from client.application import DesktopApplication
        from deployment.client import launch
        from tempfile import TemporaryDirectory
        from .test_combinations import catalog
        devices = Mock(labels=("Display", "Display"), full_desktop=False, target=object(), layout=None)
        del devices.initial_microphone, devices.microphones
        grant = replace(GRANT, audio=False, overlay=False)

        def panel(start, *, settings, **kwargs):
            for model, layout, message in (("DEEPSEEK", (BOUNDS,), "deployment model"),
                                           ("QWEN", None, "layout")):
                wrong = SessionSelection(settings.endpoint, catalog(model), catalog("QWEN").defaults,
                                         settings.local, None, layout)
                with self.subTest(model=model), self.assertRaisesRegex(PermissionError, message):
                    asyncio.run(start(grant, SessionView(grant, selection=wrong)))

        with TemporaryDirectory() as directory, patch("client.session.device.run_plan") as run:
            config = dict(client=dict(platform="macos", target="display", expected_model="QWEN",
                                      preferences_path=directory), network=dict(host="localhost", port=1234))
            launch(config, application=DesktopApplication("macos", lambda *_: devices, panel))
        devices.backend.assert_not_called()
        run.assert_not_called()

    def _roundtrip(self, *, custom_options):
        from client.app.preferences import LocalOptions
        from tempfile import TemporaryDirectory
        from client.app import SessionView
        from client.platform import BackendCapabilities
        from deployment.client import DesktopApplication, launch
        from tests.server.test_live import until
        from .test_combinations import catalog

        backend, peer = Portable(), Connection()
        grant = replace(GRANT, audio=False, overlay=False)
        channel = AsyncMock()
        channel.inspect.return_value = catalog("QWEN")
        channel.connect.return_value = peer
        features = {"input", "manual_priority", "local_stop", "input_ownership", "timed_keys",
                    "key_holds", "mouse_holds", "type_paste"}
        backend.capabilities = lambda: BackendCapabilities(
            "macos", "synthetic", frozenset({"display"}), frozenset(features))
        devices = Mock(labels=("显示器", "Display"), full_desktop=False, layout=backend.layout,
                       probe=AsyncMock(), target=object())
        budgets, plans = [], []
        from client.session.options import SessionPlan
        build = SessionPlan.__init__

        def count(plan, *args, **kwargs):
            build(plan, *args, **kwargs)
            plans.append(plan)

        class CountedSession(SessionSettings):
            def limits(self):
                budgets.append("input")
                return super().limits()

            def policy(self):
                budgets.append("media")
                return super().policy()

        @dataclass(frozen=True, slots=True)
        class ScreenOptions(LocalOptions):
            density: str = "physical"

        if custom_options:
            del devices.initial_microphone, devices.microphones
        else:
            devices.initial_microphone.return_value = (), None
        devices.backend.return_value = backend
        backend.open = Mock(wraps=backend.open)

        async def exercise(view):
            try:
                ref = backend.source.post(1)
                self.assertEqual((await peer.peer.video.get()).frame, ref)
                basis = Basis("turn", 0, ref)
                peer.commands.send(Action("op/1", 0, basis, "type", '{"text":"x"}', "begin"))
                peer.commands.send(Action("op/1", 0, basis, "type", "{}", "commit", 1))
                await until(lambda: any(isinstance(item, Receipt) for item in peer.reports))
                result, = [item for item in peer.reports if isinstance(item, Receipt)]
                self.assertEqual((result.action_id, result.status), ("op/1", "completed"))
            finally:
                view.stop()
                await until(lambda: view.snapshot().done)

        def panel(start, *, settings, **kwargs):
            def wait(coro):
                return asyncio.run_coroutine_threadsafe(coro, settings.loop).result(5)
            settings.load(wait(settings.inspect()))
            devices.backend.assert_not_called()
            self.assertEqual(budgets, ["input", "media"])
            self.assertEqual(plans, [])
            view = SessionView(grant, selection=settings.validate())
            view.launch(start, loop=settings.loop)
            wait(exercise(view))
            self.assertEqual(view.snapshot().error, "")

        app = DesktopApplication("macos", lambda *_: devices, panel,
                                 preferences=ScreenOptions if custom_options else None, settings=CountedSession)
        with TemporaryDirectory() as folder, patch("deployment.client.transport", return_value={}), \
                patch("deployment.client.Connection", return_value=channel):
            config = dict(platform="macos", target="display", preferences_path=folder)
            if custom_options:
                config.update(frame_age_s=12, density="logical", manual_priority=False)
            with patch.object(SessionPlan, "__init__", count):
                launch(dict(client=config, input={"timeline": False}, network=dict(host="localhost", port=1234)), applications=(app,))
        self.assertEqual(len(plans), 1)
        self.assertIs(plans[0].limits, backend.open.call_args.args[2])
        self.assertIs(plans[0].options, backend.open.call_args.args[1])
        self.assertEqual(budgets, ["input", "media"])
        if custom_options:
            self.assertEqual(devices.backend.call_args.args[1].density, "logical")
            offer, options, limits = backend.open.call_args.args
            self.assertEqual(limits.frame_age_s, 12)
            self.assertFalse(offer.manual_priority)
            self.assertNotIn("density", repr(offer))
            self.assertNotIn("density", repr(options))
        devices.probe.assert_awaited_once()
        channel.connect.assert_awaited_once_with(backend.opened[0])
        channel.close.assert_awaited_once()
        self.assertTrue(backend.source.closed and peer.closed)
        self.assertEqual(backend.source.audio_runs, 0)
        backend.join.assert_called_once()


class NativeFixture(Device):
    cleanup_failed = False

    def bind_submit(self, permit):
        self.permit = permit

    def cleanup_up(self, key):
        self.up(key)


class PortableApproval(unittest.TestCase):
    def test_probe_never_authorizes_a_changed_intent_without_windows_ui(self):
        from client.app.approval import Approved, Pending, StartIntent, availability
        from client.app.preferences import ProfileSettings
        from shared.protocol.preferences import Catalog, Preferences
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            settings = ProfileSettings(Mock(), folder, "en", platform="macos")
            self.assertFalse(availability(settings, "QWEN").start)
            catalog = Catalog(Preferences("QWEN", "en", 1., True, "fixed", 128),
                              ("thinking",), 512, True, True, True)
            settings.load(catalog)
            request = StartIntent.capture(settings, input=True, overlay=True, audio=True,
                                          microphone=False, display=True)
            self.assertIs(request.approve(settings, "DEEPSEEK", 1), Pending.BLOCKED)
            # Missing capability declarations must block the grant.
            self.assertIs(request.approve(settings, "QWEN", 1), Pending.BLOCKED)
            from shared.protocol.desktop import DesktopCatalog, DesktopSupport
            settings.load(DesktopCatalog(catalog.defaults, catalog.editable, 512, True, True, True,
                                         DesktopSupport(("macos",), ("short_js",))))
            settings.save(warm_check=False)
            request = StartIntent.capture(settings, input=True, overlay=True, audio=True,
                                          microphone=False, display=True)
            self.assertIs(request.approve(settings, "QWEN", 1), Pending.CHECK)
            self.assertIs(replace(request, input=False).approve(settings, "QWEN", 1, checked=request),
                          Pending.BLOCKED)
            accepted = request.approve(settings, "QWEN", 1, checked=request)
            self.assertIsInstance(accepted, Approved)
            self.assertTrue(accepted.grant.input and accepted.grant.overlay)
            self.assertFalse(accepted.grant.audio)
            self.assertEqual(accepted.selection.selected, catalog.defaults)
            settings.save(thinking=224)
            self.assertIs(request.approve(settings, "QWEN", 2, checked=request), Pending.BLOCKED)


class ConfigOwnership(unittest.TestCase):
    def test_one_final_offer_per_handshake_for_all_wire_shapes(self):
        from client.session.device import prepare_offer
        from client.session.options import SessionCallbacks
        from shared.protocol.desktop import WINDOWS, DesktopOffer
        from shared.protocol.preferences import Preferences
        prefs = Preferences("QWEN", "en", 1., True, "fixed", 128)
        plan = SessionSettings(transport="canvas", persistent_marks=True)
        checked = []
        validate = DesktopOffer.__post_init__

        def check(offer):
            validate(offer)
            checked.append(offer)

        for profile, shape in ((WINDOWS, DesktopOffer),
                                       (DesktopProfile("macos", "display"), DesktopOffer),
                                       (DesktopProfile("linux", "window", "short_js"), DesktopOffer)):
            with self.subTest(profile=profile), patch.object(DesktopOffer, "__post_init__", check):
                checked.clear()
                backend = Portable()
                backend.describe = lambda _: profile
                callbacks = SessionCallbacks(show=Mock(), speech_ack=Mock())
                options = replace(BASIC_INPUT, platform=profile.platform, type_paste=True)
                offer = prepare_offer(GRANT, backend, options, plan, callbacks, prefs, None, profile)
                self.assertIs(type(offer), shape)
                self.assertEqual(checked, [offer])
                self.assertIs(checked[0], offer)
                self.assertIs(offer.preferences, prefs)
                self.assertEqual(offer.transport, "source" if profile.target == "window" else "canvas")
                self.assertTrue(offer.type_paste and offer.persistent_marks and offer.voice_receipts)
                self.assertFalse(backend.opened)

    def test_negotiated_flags_cover_all_and_only_shared_input_fields(self):
        from client.input.contract import OFFER_FLAGS
        from client.platform import BackendCapabilities
        from shared.protocol.desktop import DesktopOffer
        expected = {f.name for f in fields(DesktopOffer)} & {f.name for f in fields(InputOptions)}
        self.assertEqual(set(OFFER_FLAGS), expected)
        options = InputOptions(**dict.fromkeys(expected, True), game_mode=True, tap_ms=80, timeline=False)
        offer = desktop_offer(GRANT, (BOUNDS,), options)
        features = frozenset(expected | {"local_stop", "manual_priority", "input", "overlay", "audio"})
        full = BackendCapabilities("windows", "synthetic", frozenset({"desktop"}), features)
        full.validate(offer)
        for flag in expected:
            with self.subTest(flag=flag), self.assertRaisesRegex(PermissionError, flag):
                replace(full, features=features - {flag}).validate(offer)

    def test_headless_rejects_a_conflicting_local_target_before_open(self):
        from client.session.headless import HeadlessSelection
        choice = HeadlessSelection(model="QWEN", profile=DesktopProfile("macos", "display"),
                                   monitors=(BOUNDS,), options=replace(BASIC_INPUT, platform="macos"))
        for target in ("display", "monitor"):
            choice.configured({"client": {"platform": "macos", "target": target}})
        for target in ("desktop", "window", "invalid", False):
            with self.subTest(target=target), self.assertRaises(ValueError):
                choice.configured({"client": {"platform": "macos", "target": target}})

    def test_device_selection_reuses_frozen_options_until_a_real_change(self):
        from client.session.options import DevicePolicy
        from client.app.preferences import LocalOptions
        policy = DevicePolicy.from_config({"client": {}})
        with self.assertRaises(ValueError):
            policy.select("legacy")
        with self.assertRaises(ValueError):
            policy.select("legacy", local=LocalOptions())
        different = policy.select("short_js")
        self.assertTrue(different.timeline)
        self.assertTrue(policy.options.timeline)
        self.assertIs(different, policy.options)
        with self.assertRaises(ValueError):
            policy.select("legacy", local=Mock(action_protocol="legacy", type_paste=1, game_mode=False))

    def test_granted_plan_is_built_once_after_confirmation(self):
        from client.session.options import SessionPlan
        from client.session.headless import HeadlessSelection
        choice = HeadlessSelection(model="QWEN", profile=DesktopProfile("macos", "display"),
                                   monitors=(BOUNDS,), options=replace(BASIC_INPUT, platform="macos"))
        plans = []
        init = SessionPlan.__init__

        def count(plan, *args, **kwargs):
            init(plan, *args, **kwargs)
            plans.append(plan)

        with patch.object(SessionPlan, "__init__", count):
            result = choice.plan(GRANT, SessionSettings())
        self.assertEqual(len(plans), 1)
        self.assertIs(plans[0], result)
        self.assertTrue(result.wait_for_asr)

    def test_approved_options_are_checked_without_rebuilding_device_policy(self):
        from client.session.headless import HeadlessSelection
        from client.session.options import DevicePolicy

        choice = HeadlessSelection(model="QWEN", profile=DesktopProfile("linux", "display"),
                                   monitors=(BOUNDS,), options=replace(BASIC_INPUT, platform="linux"))
        config = {"client": {"platform": "linux"}, "input": {"type_paste": False, "tap_ms": 35}}
        with patch.object(DevicePolicy, "from_config", side_effect=AssertionError("compiled twice")):
            choice.configured(config)
            for invalid in ({"type_paste": 0}, {"tap_ms": 35.0}, {"tap_ms": 36}, {"missing": 4}):
                with self.subTest(values=invalid), self.assertRaises(ValueError):
                    choice.configured(config | {"input": invalid})

    def test_device_factory_cannot_replace_authorized_session_settings(self):
        from client.app import SessionView
        from client.application import DesktopApplication
        from deployment.client import launch
        from types import SimpleNamespace
        grant = replace(GRANT, audio=False, overlay=False)
        backend = Portable()
        config = dict(client=dict(platform="macos", preflight=False, frame_age_s=17),
                      network=dict(host="localhost", port=1234))
        override = SessionSettings(frame_age_s=22, transport="canvas", persistent_marks=True)
        devices = SimpleNamespace(labels=("Display", "Display"), target=object(), full_desktop=False,
                                  backend=Mock(return_value=(backend, override)))

        def panel(start, **kwargs):
            asyncio.run(start(grant, SessionView(grant)))

        app = DesktopApplication("macos", lambda *_: devices, panel)
        with patch("deployment.client.transport", return_value={}), patch("client.session.device.run_plan") as run:
            with self.assertRaisesRegex(TypeError, "DesktopBackend"):
                launch(config, application=app)
            devices.backend.assert_called_once()
            run.assert_not_called()
        self.assertFalse(backend.opened)

    def test_unchanged_launch_budgets_have_no_per_consumer_defaults(self):
        a = SessionSettings().bind(InputOptions())
        b = SessionSettings().bind(InputOptions())
        self.assertIs(a.policy, b.policy)
        self.assertIs(a.limits, b.limits)
        self.assertIsNot(a, b)
        for key, value in (("action_lifetime_s", 120.0), ("video_retries", 2.0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                SessionSettings(**{key: value}).bind(InputOptions())

    def test_only_budget_fields_enter_through_the_flat_config(self):
        from client.session.options import SessionChoices
        from client.platform.windows.session import WindowsSettings
        local = {"frame_age_s": 27, "action_lifetime_s": 85, "audio_max_age_ms": 200,
                 "video_retries": 0, "mapping": "vk", "manual_priority": False,
                 "wait_for_asr": True, "audio_enabled": False, "confirmed_layout": (BOUNDS,)}
        for cls in (SessionSettings, WindowsSettings):
            value = cls.from_local(local)
            for key, default in asdict(SessionChoices()).items():
                self.assertEqual(getattr(value, key), default)
            plan = value.bind(InputOptions())
            self.assertEqual(plan.limits, InputLimits(frame_age_s=27, action_lifetime_s=85))
            self.assertEqual(plan.policy, SessionPolicy(audio_max_age_ms=200, video_retries=0))
            self.assertFalse(set(asdict(plan)) & set(local) - set(asdict(SessionChoices())))
            self.assertFalse(hasattr(plan, "mapping"))
        self.assertIsNone(value.confirmed_layout)
        self.assertEqual(value.mapping, "paired")
        self.assertEqual(SessionSettings().bind(InputOptions()).limits.frame_age_s, 60)
        self.assertIs(SessionSettings().limits(), WindowsSettings().limits())

    def test_registered_platform_adds_an_option_without_modifying_shared_fields(self):
        from client.application import DesktopApplication, local_options
        from client.app.preferences import LocalOptions
        from client.session.options import DevicePolicy
        from client.session.headless import HeadlessSelection
        from client.platform.windows.session import WindowsSettings

        @dataclass(frozen=True, slots=True)
        class LocalDisplay(LocalOptions):
            monitor_mode: str = "logical"

        config = {"client": {"platform": "macos", "monitor_mode": "physical",
                             "mapping": "invalid", "manual_priority": False, "transport": "source"}}
        policy = DevicePolicy.from_config(config)
        app = DesktopApplication("macos", Mock(), Mock(), preferences=LocalDisplay)
        local = local_options("macos", app).from_local(config["client"], policy.options)
        self.assertEqual(local.monitor_mode, "physical")
        self.assertFalse(hasattr(local, "mapping"))
        self.assertNotIn("monitor_mode", {f.name for f in fields(LocalOptions)})
        self.assertNotIn("monitor_mode", {f.name for f in fields(WindowsSettings)})
        options = policy.select(local.action_protocol, local=local)
        headless = HeadlessSelection(model="QWEN", profile=DesktopProfile("macos", "display", "short_js", options.timeline),
                                     monitors=(BOUNDS,), manual_priority=False, options=options, transport=local.transport)
        settings = SessionSettings.from_local(config["client"])
        gui = settings.for_grant(GRANT, manual_priority=local.manual_priority,
                                 transport=local.transport).bind(options)
        self.assertEqual(gui, headless.plan(GRANT, headless.configured(config)))
        self.assertIs(gui.options, options)
        self.assertFalse(gui.manual_priority)
        self.assertTrue(gui.wait_for_asr)
        limits, policy = InputLimits(capacity=5), SessionPolicy(audio_retries=0)
        typed = headless.plan(GRANT, settings, limits=limits, policy=policy)
        self.assertIs(typed.limits, limits)
        self.assertIs(typed.policy, policy)


class NativeAssembly(unittest.IsolatedAsyncioTestCase):
    async def test_optional_tracks_and_fast_paths_can_be_absent(self):
        class VideoOnly:
            def __init__(self):
                self.source = Source()
                self.frames, self.stop = self.source.frames, self.source.stop
                self.rect_for = lambda *_: None

        class Minimal(NativeFixture):
            paste = press_chord = click = None

        source, device = VideoOnly(), Minimal()
        options = BASIC_INPUT
        build = Mock(return_value=source)
        def assemble(grant, options):
            offer = desktop_offer(grant, (BOUNDS,), options)
            return native_desktop(offer, options, InputLimits(), capture=build,
                                  device=device, controls=Switch)
        with self.assertRaisesRegex(TypeError, "paste"):
            assemble(GRANT, replace(options, type_paste=True))
        build.assert_not_called()
        with self.assertRaisesRegex(TypeError, "audio"):
            assemble(GRANT, options)
        self.assertTrue(source.source.closed)
        build.return_value = VideoOnly()
        desktop = assemble(replace(GRANT, audio=False), options)
        try:
            ref = desktop.capture.source.post(1)
            self.assertTrue(desktop.input.bind(ref, (BOUNDS,)))
            desktop.input.submit(Action("op/1", 0, Basis("turn", 0, ref), "type", '{"text":"abc"}'))
            async with asyncio.timeout(2):
                async for event in desktop.input.receipts():
                    if isinstance(event, Receipt):
                        self.assertEqual(event.status, "completed")
                        break
                else:
                    self.fail("missing result")
        finally:
            desktop.capture.stop()
            await desktop.input.aclose()

    async def test_platform_provides_hardware_only(self):
        for platform in ("macos", "linux", "windows"):
            with self.subTest(platform=platform):
                source, device, timer = Source(), NativeFixture(), Mock()
                source.join = Mock(return_value=True)
                options = replace(BASIC_INPUT, platform=platform)
                offer = desktop_offer(GRANT, (BOUNDS,), options, profile=DesktopProfile(platform, "display"))
                factory = Mock(return_value=source)
                desktop = native_desktop(offer, options, InputLimits(), capture=factory, device=device,
                                         controls=Switch, encoder=AvEncoder(fps=24), precision_waiter=timer)
                try:
                    self.assertIsInstance(desktop.encoder, SessionEncoder)
                    self.assertIs(desktop.join, source.join)
                    self.assertTrue(callable(device.permit))
                    factory.assert_called_once_with(24)
                    timer.assert_not_called()
                    self.assertEqual((source.video_runs, source.audio_runs), (0, 0))
                finally:
                    source.stop()
                    await desktop.input.aclose()

    async def test_native_mapping_is_bound_at_capture_and_not_requeried_on_submit(self):
        source, device = Source(), NativeFixture()
        options = replace(BASIC_INPUT, platform="macos")
        profile = DesktopProfile("macos", "display")
        offer = desktop_offer(GRANT, (BOUNDS,), options, profile=profile)
        mapping = DisplayMap(BOUNDS, (-256, 0, 0, 384))
        maps_for = Mock(return_value=(mapping,))
        desktop = native_desktop(offer, options, InputLimits(), capture=lambda fps: source,
                                 device=device, controls=Switch, maps_for=maps_for)
        try:
            frame = source.post(1)
            self.assertTrue(desktop.input.bind(frame, (BOUNDS,)))
            maps_for.side_effect = AssertionError("queried the current layout instead of the frame")
            desktop.input.submit(Action("op/1", 0, Basis("turn", 0, frame), "mousemove",
                                        '{"x":200,"y":360}'))
            async with asyncio.timeout(2):
                async for event in desktop.input.receipts():
                    if isinstance(event, Receipt):
                        self.assertEqual(event.status, "completed")
                        break
                else:
                    self.fail("missing device receipt")
            self.assertEqual(device.pointer, (-156, 180))
            maps_for.assert_called_once_with(frame)
        finally:
            source.stop()
            await desktop.input.aclose()

    async def test_capability_mismatch_before_source_creation(self):
        options = replace(BASIC_INPUT, platform="linux")
        profile = DesktopProfile("linux", "display")
        offer = desktop_offer(GRANT, (BOUNDS,), options, profile=profile)
        factory = Mock()
        for mismatch in (replace(options, platform="macos"), replace(options, type_paste=True)):
            with self.assertRaises(PermissionError):
                native_desktop(offer, mismatch, InputLimits(), capture=factory, device=NativeFixture(),
                               controls=Switch)
        factory.assert_not_called()

    async def test_bad_native_hooks_close_timer_and_source_even_when_timer_close_fails(self):
        options = InputOptions(platform="linux", timeline=True, input_ownership=True, timed_keys=True)
        profile = DesktopProfile("linux", "display", "short_js", True)
        offer = desktop_offer(GRANT, (BOUNDS,), options, profile=profile)
        source, timer = Source(), Mock()
        timer.close.side_effect = OSError("private driver details")
        with self.assertRaisesRegex(TypeError, "authorization") as caught:
            native_desktop(offer, options, InputLimits(), capture=lambda fps: source, device=Device(),
                           controls=Switch, precision_waiter=lambda: timer)
        timer.close.assert_called_once()
        self.assertTrue(source.closed)
        self.assertEqual(caught.exception.__notes__, ["timer close also failed: OSError"])


class Assembly(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend = Portable()
        self.grant = replace(GRANT, audio=False, overlay=False)
        self.options = replace(BASIC_INPUT, platform="macos")
        self.link = Connection()
        self.link.commands.send(None)
        self.open = AsyncMock(return_value=self.link)

    async def run_client(self):
        return await run_device(self.grant, self.backend, options=self.options, opener=self.open)

    def check_closed(self):
        self.assertTrue(self.backend.source.closed)
        self.backend.closed.assert_awaited_once()
        self.backend.join.assert_called_once()

    async def test_windows_typed_limits_replace_only_their_budget_and_keep_device_fields_local(self):
        from client.platform.windows import session as win
        from client.platform.windows.capture import Window
        options = InputOptions()
        settings = win.WindowsSettings(frame_age_s=60, video_retries=1, paste_read_ms=87)
        limits = InputLimits(frame_age_s=7, shutdown_ms=2100)
        policy = SessionPolicy(audio_retries=4)
        with patch("client.session.device.run_plan") as run:
            for extra in (dict(limits=limits), dict(policy=policy), dict(limits=limits, policy=policy)):
                await win.run_windows(GRANT, Window(42), options=options, opener=AsyncMock(),
                                      settings=settings, mapping="paired", manual_priority=False, **extra)
                _, backend, plan = run.await_args.args
                self.assertEqual(backend.settings.paste_read_ms, 87)
                self.assertFalse(plan.manual_priority)
                self.assertFalse(hasattr(plan, "mapping"))
                if "limits" in extra:
                    self.assertIs(plan.limits, limits)
                else:
                    self.assertEqual(plan.limits.frame_age_s, 60)
                if "policy" in extra:
                    self.assertIs(plan.policy, policy)
                else:
                    self.assertEqual(plan.policy.video_retries, 1)
            with self.assertRaises(TypeError):
                await win.run_windows(GRANT, Window(42), options=options, opener=AsyncMock(), limits="7")
            self.assertEqual(run.await_count, 3)

    async def test_common_launch_limits_are_local_and_join_uses_configured_timeout(self):
        settings = SessionSettings(frame_age_s=32, action_lifetime_s=90, manual_priority=False)
        self.backend.open = Mock(wraps=self.backend.open)
        await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                         settings=settings, policy=SessionPolicy(capture_join_timeout=.7))
        self.backend.join.assert_called_once_with(.7)
        offer, _, limits = self.backend.open.call_args.args
        self.assertFalse(offer.manual_priority)
        self.assertEqual((limits.frame_age_s, limits.action_lifetime_s), (32, 90))
        self.assertNotIn("frame_age_s", repr(offer))

    async def test_profile_only_pin_does_not_relax_a_prior_explicit_layout(self):
        profile = self.backend.describe(self.options)
        with self.assertRaisesRegex(PermissionError, "layout changed"):
            await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                             confirmed_target=(profile, None))
        self.assertFalse(self.backend.opened)
        await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                         confirmed_target=profile)
        self.check_closed()

    async def test_invalid_typed_limits_never_reach_backend(self):
        for key in ("policy", "limits"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                                 **{key: object()})
        self.assertFalse(self.backend.opened)

    async def test_original_keywords_and_settings_entry_cannot_override_native_identity(self):
        with self.assertRaises(TypeError):
            await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                             input_domain="not-a-session-option")
        self.assertFalse(self.backend.opened)
        await run_device(self.grant, self.backend, options=self.options, opener=self.open,
                         transport="source", manual_priority=False, wait_for_asr=True)
        self.assertFalse(self.backend.opened[0].manual_priority)
        self.check_closed()

    async def test_setup_and_cleanup_failures_keep_primary_cause(self):
        self.backend.controls = Mock(side_effect=ValueError("bad controls"))
        self.backend.source.stop = Mock(side_effect=OSError("bad driver"))
        with self.assertRaisesRegex(ValueError, "bad controls") as raised:
            await self.run_client()
        self.assertIn("capture stop also failed: OSError", raised.exception.__notes__)
        self.backend.closed.assert_awaited_once()
        self.backend.join.assert_called_once()

    async def test_same_offer_at_device_and_peer(self):
        await self.run_client()
        offer, = self.backend.opened
        self.assertEqual((offer.profile.platform, offer.monitors), ("macos", (BOUNDS,)))
        self.open.assert_awaited_once_with(offer)
        self.assertTrue(self.link.closed)
        self.check_closed()

    async def test_profile_mismatch_precedes_device_open(self):
        self.options = InputOptions(platform="windows")
        with self.assertRaisesRegex(ValueError, "differs"):
            await self.run_client()
        self.assertFalse(self.backend.opened)
        self.open.assert_not_awaited()

    async def test_local_setup_failure_releases_both_devices(self):
        self.backend.controls = Mock(side_effect=ValueError("invalid controls"))
        with self.assertRaisesRegex(ValueError, "invalid controls"):
            await self.run_client()
        self.open.assert_not_awaited()
        self.check_closed()

    async def test_stop_failure_still_closes_input_and_peer(self):
        controls = Switch(None)
        controls.stop = Mock(side_effect=RuntimeError("failed to stop"))
        self.backend.controls = lambda callback: controls
        with self.assertRaisesRegex(RuntimeError, "failed to stop"):
            await self.run_client()
        self.check_closed()
        self.assertTrue(controls.closed and self.link.closed)

    async def test_refusal_survives_failed_stop_without_exposing_device_details(self):
        controls = Switch(None)
        controls.stop = Mock(side_effect=OSError("private device label"))
        self.backend.controls = lambda callback: controls
        self.open.side_effect = PermissionError("refused")
        with self.assertRaisesRegex(PermissionError, "refused") as error:
            await self.run_client()
        self.check_closed()
        self.assertTrue(controls.closed)
        self.assertEqual(error.exception.__notes__, ["session teardown also failed: OSError"])

    async def test_control_start_error_survives_concurrent_cleanup_failures(self):
        controls = Switch(None)
        controls.start = Mock(side_effect=ValueError("control setup failed"))
        controls.stop = Mock(side_effect=OSError("stop failed"))
        controls.close = Mock(side_effect=OSError("close failed"))
        self.backend.controls = lambda callback: controls
        with self.assertRaisesRegex(ValueError, "control setup failed") as error:
            await self.run_client()
        self.check_closed()
        controls.close.assert_called_once()
        self.open.assert_not_awaited()
        self.assertIn("ExceptionGroup", error.exception.__notes__[0])

    async def test_join_failure_preserves_connection_error(self):
        self.backend.join.return_value = False
        self.open.side_effect = PermissionError("rejected")
        with self.assertRaisesRegex(PermissionError, "rejected") as exc:
            await self.run_client()
        self.check_closed()
        self.assertIn("native capture did not exit", exc.exception.__notes__[0])

    async def test_cleanup_notes_never_expose_raw_driver_messages(self):
        self.backend.join.side_effect = OSError("private endpoint")
        self.open.side_effect = PermissionError("denied")
        with self.assertRaisesRegex(PermissionError, "denied") as caught:
            await self.run_client()
        self.assertEqual(caught.exception.__notes__, ["capture teardown also failed: OSError"])
        self.check_closed()

    async def test_failed_setup_still_closes_device(self):
        self.backend.controls = Mock(side_effect=ValueError("setup"))
        self.backend.source.stop = Mock(side_effect=RuntimeError("stop"))
        with self.assertRaisesRegex(ValueError, "setup") as caught:
            await self.run_client()
        self.assertIn("capture stop also failed: RuntimeError", caught.exception.__notes__)
        self.backend.closed.assert_awaited_once()
        self.backend.join.assert_called_once()

    async def test_join_failure_after_clean_exit_is_reported(self):
        self.backend.join.return_value = False
        with self.assertRaisesRegex(TimeoutError, "native capture did not exit"):
            await self.run_client()
        self.check_closed()
