"""Panel checks using only a manual clock, fake widgets and synthetic offers."""

import asyncio
import ctypes
from concurrent.futures import Future
from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from client.app import SessionView
from client.app.windows._panel import Panel, _summary
from client.app.windows._windows import Windows
from client.app.preferences import LocalOptions, ProfileSettings
from client.session.offer import desktop_offer
from deployment.live import Endpoint
from shared.events import SpeechAck
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from tests.integration.test_windows_session import BOUNDS, OPTIONS
from tests.windows_controls.test_app import GRANT, Variable


CATALOG = DesktopCatalog(Preferences("QWEN", "en", 1., True, "fixed", 128),
                  ("language", "scale", "thinking"), 512, True, True, True, DesktopSupport(("windows",), ("short_js",)))


def widget(*args, **kwargs):
    return Mock(**kwargs)


def text(label):
    return label.configure.call_args.kwargs["text"]


class PanelChecks(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ctypes, "WinDLL", create=True, side_effect=AssertionError))
        self.enterContext(patch("client.app.windows._panel.CanvasLayer"))
        self.launch = self.enterContext(patch.object(SessionView, "launch", autospec=True))
        self.now = 0.
        self.enterContext(patch("client.app._preflight.monotonic", lambda: self.now))
        self.pending = []
        self.enterContext(patch("client.app._preflight.asyncio.run_coroutine_threadsafe",
                                side_effect=lambda job, loop: self.pending.append(job)))
        self.addCleanup(lambda: [job.close() for job in self.pending])
        self.root, self.windows, self.tk, self.ttk = Mock(), Mock(), Mock(), Mock()
        self.windows.wake_requested.return_value = False
        self.tk.BooleanVar = Variable
        indicator = self.tk.Toplevel.return_value
        indicator.winfo_screenwidth.return_value = 1024
        indicator.winfo_reqwidth.return_value = 400
        self.ttk.Button.side_effect = self.ttk.Label.side_effect = widget
        self.ttk.Combobox.side_effect = self.ttk.Checkbutton.side_effect = widget
        self.directory = self.enterContext(TemporaryDirectory())
        self.probe = AsyncMock(return_value=CATALOG)
        self.settings = ProfileSettings(self.probe, self.directory, "en", loop=object(),
                                        microphone=SimpleNamespace(name="Synthetic"))
        self.settings.load(CATALOG)
        self.panel = self.build()

    def build(self, model="QWEN", pin=True):
        return Panel(self.root, self.tk, self.ttk, self.windows, Mock(), "Test", "Peer", None,
                     "en", allow_overlay=True, overlay_target=object(), settings=self.settings,
                     expected_model=model, persistent_marks=pin)

    def test_direct_discovery_never_starts_or_substitutes_an_unavailable_device(self):
        from client.app._microphones import DirectMicrophone
        from client.platform.windows.capture import Microphone

        mic = Microphone("id", "Synthetic", True)
        picker = DirectMicrophone(Mock(), "id", Mock())
        results = [Future(), Future()]
        with patch("client.app._microphones.enumerate_async", side_effect=results) as read:
            panel = Panel(self.root, self.tk, self.ttk, self.windows, Mock(), "Screen", "Peer",
                          None, "en", direct_audio=picker)
            read.assert_called_once()
            panel._start()
            panel.authorize()
            self.launch.assert_not_called()
            self.assertIn("Checking microphones", text(panel.message))
            results[0].set_result((mic,))
            panel.tick()
            self.assertEqual(panel.microphone, mic.name)
            self.assertIs(panel.start.keywords["microphone"], mic)
            self.launch.assert_not_called()
            panel._start()
            results[1].set_result((replace(mic, endpoint_id="different"),))
            panel.tick()
            self.assertIsNone(panel.microphone)
            self.assertFalse(panel._selection().audio)
            self.assertIsNone(panel.start.keywords["microphone"])
            panel.start_button.command()
            self.launch.assert_called_once()
            self.assertFalse(panel.view.grant.audio)

    def test_changed_default_even_with_same_name_cannot_complete_pending_click(self):
        from client.app._microphones import DirectMicrophone
        from client.platform.windows.capture import Microphone

        original = Microphone("first", "Same name", True)
        replacement = replace(original, endpoint_id="second")
        results = [Future() for _ in range(3)]
        picker = DirectMicrophone(Mock(), "default", Mock())
        with patch("client.app._microphones.enumerate_async", side_effect=results):
            panel = Panel(self.root, self.tk, self.ttk, self.windows, Mock(), "Screen", "Peer",
                          None, "en", direct_audio=picker)
            results[0].set_result((original,))
            panel.tick()
            panel.start_button.command()
            results[1].set_result((replacement,))
            panel.tick()
            self.launch.assert_not_called()
            panel.start_button.command()
            results[2].set_result((replacement,))
            panel.tick()
            self.launch.assert_called_once()
            self.assertIs(panel.start.keywords["microphone"], replacement)

    def test_language_switch_keeps_one_privacy_indicator(self):
        panel = self.panel
        panel._navigate("settings")
        count = self.tk.Toplevel.call_count
        panel._change("language", "zh")
        self.assertTrue(panel.zh)
        panel._change("language", "en")
        self.assertFalse(panel.zh)
        self.assertEqual(self.tk.Toplevel.call_count, count)
        panel.overlay.destroy.assert_not_called()

    def test_refresh_reads_one_decision_but_a_click_rechecks_eligibility(self):
        from unittest.mock import PropertyMock
        with patch.object(ProfileSettings, "incompatible", new_callable=PropertyMock) as reason:
            reason.return_value = None
            self.panel._availability()
            self.assertEqual(reason.call_count, 1)
            self.assertEqual(self.panel.start_button.configure.call_args.kwargs["state"], "normal")
            reason.return_value = "protocol"
            self.panel.start_button.command()
            self.assertEqual(self.panel.page, "home")
            self.launch.assert_not_called()
            reason.reset_mock()
            self.panel._availability()
            self.assertEqual(reason.call_count, 1)
            self.assertIn("unavailable", text(self.panel.message))
            self.assertEqual(self.panel.start_button.configure.call_args.kwargs["state"], "disabled")

    def _with_picker(self):
        self.settings.microphone = SimpleNamespace(endpoint_id="device-1", name="Synthetic")
        self.settings.devices = (self.settings.microphone,)
        self.settings.microphone_key = "device-1"
        self.settings.list_devices = Mock(side_effect=AssertionError("must not block Tk"))
        self.queries = []

        def request(read):
            self.assertIs(read, self.settings.list_devices)
            job = Future()
            job.set_running_or_notify_cancel()
            self.queries.append(job)
            return job

        self.enterContext(patch("client.app._microphones.enumerate_async", request))
        self.panel = self.build()
        return self.panel

    def test_start_rechecks_the_same_microphone_after_discovery(self):
        panel = self._with_picker()
        panel.start_button.command()
        panel.authorize()
        self.launch.assert_not_called()
        panel.tick()
        self.assertIn("Checking microphones", text(panel.message))
        self.queries[0].set_result(self.settings.devices)
        panel.tick()
        panel.tick()
        self.launch.assert_called_once()
        self.assertTrue(panel.view.grant.audio)
        self.assertEqual(panel.view.selection.microphone.endpoint_id, "device-1")

    def test_device_loss_does_not_switch_the_click_to_a_different_default(self):
        panel = self._with_picker()
        panel.start_button.command()
        self.queries[0].set_result((SimpleNamespace(endpoint_id="other", name="USB", default=True),))
        panel.tick()
        self.launch.assert_not_called()
        self.assertIsNone(self.settings.microphone)
        self.assertFalse(panel._selection().audio)

    def test_cancelled_picker_does_not_complete_a_new_click(self):
        panel = self._with_picker()
        panel.start_button.command()
        panel.cancel.command()
        panel.start_button.command()
        self.assertEqual(len(self.queries), 1)
        self.queries[0].set_result(self.settings.devices)
        panel.tick()
        self.assertEqual(len(self.queries), 2)
        self.launch.assert_not_called()
        panel.close()
        self.queries[1].set_result(self.settings.devices)
        panel.tick()
        self.launch.assert_not_called()
        self.root.quit.assert_called_once()

    def test_stuck_device_list_allows_only_fresh_click_without_audio(self):
        panel = self._with_picker()
        with patch("client.app._microphones.monotonic", return_value=0.):
            panel.start_button.command()
        with patch("client.app._microphones.monotonic", return_value=6.):
            panel.tick()
        self.launch.assert_not_called()
        self.assertFalse(panel._selection().audio)
        self.assertIsNone(self.settings.microphone)
        self.queries[0].set_result((SimpleNamespace(endpoint_id="device-1", name="Synthetic"),))
        panel.tick()
        self.assertIsNone(self.settings.microphone)
        panel.start_button.command()
        self.launch.assert_called_once()
        self.assertFalse(panel.view.grant.audio)

    def test_device_refresh_cannot_apply_obsolete_input_choices(self):
        panel = self._with_picker()
        panel.start_button.command()
        self.settings.load(replace(CATALOG, input=False))
        self.queries[0].set_result(self.settings.devices)
        panel.tick()
        self.launch.assert_not_called()

    def test_failed_picker_preserves_other_settings_without_disclosing_native_errors(self):
        panel = self._with_picker()
        panel._navigate("settings")
        panel._change("language", "zh")
        self.queries[0].set_exception(OSError("private endpoint"))
        panel.tick()
        self.assertTrue(panel.zh)
        self.assertEqual(panel.page, "settings")
        self.assertNotIn("private", text(panel.message))
        self.assertIsNone(self.settings.microphone)
        self.launch.assert_not_called()

    def test_one_click_uses_visible_features_and_new_scope_without_saving_rights(self):
        from pathlib import Path
        panel = self.panel
        self.assertEqual(set(panel.pages), {"home", "settings"})
        for feature in ("Test", "Peer", "Input", "Mic", "Synthetic", "Captions"):
            self.assertIn(feature, text(panel.access))
        panel.tick()
        self.launch.assert_not_called()
        panel.start_button.command()
        self.launch.assert_called_once()
        previous = panel.view.grant
        self.assertTrue(previous.input and previous.audio and previous.overlay)
        panel.finish("done")
        self.settings.load(CATALOG)
        panel._checked()
        panel.configure_button.command()
        self.settings.load(replace(CATALOG, input=False, overlay=False))
        panel._done()
        self.assertNotIn("Input", text(panel.access))
        self.assertNotIn("Captions", text(panel.access))
        panel.start_button.command()
        grant = panel.view.grant
        self.assertNotEqual(grant.scope, previous.scope)
        self.assertTrue(grant.audio)
        self.assertFalse(grant.input or grant.overlay)
        self.assertEqual(list(Path(self.directory).iterdir()), [])

    def test_service_limits_clip_features_before_click_and_after_rebuild(self):
        panel = self.panel
        for key, label in (("input", "Input"), ("audio", "Mic"), ("overlay", "Captions")):
            with self.subTest(feature=key):
                self.settings.load(replace(CATALOG, **{key: False}))
                panel._checked()
                self.assertNotIn(label, text(panel.access))
                self.assertFalse(panel._available_features()[key])
                panel.start_button.command()
                grant = panel.view.grant
                for other in ("input", "audio", "overlay"):
                    self.assertEqual(getattr(grant, other), other != key)
                panel.finish("done")

    def test_lost_connection_while_scanning_cannot_start_after_recovery(self):
        panel = self._with_picker()
        panel.start_button.command()
        self.probe.side_effect = OSError("offline")
        self.begin_probe()
        self.complete()
        self.probe.side_effect = None
        self.begin_probe(1.)
        self.complete()
        self.queries[0].set_result(self.settings.devices)
        panel.tick()
        self.launch.assert_not_called()

    def test_cold_recheck_cancel_and_changed_device_never_bypass_click(self):
        self.settings.save(warm_check=False)
        panel = self.panel
        panel.start_button.command()
        self.assertTrue(panel._intent)
        self.begin_probe(0.)
        panel.cancel.command()
        self.complete()
        self.launch.assert_not_called()
        panel.start_button.command()
        self.begin_probe(0.)
        self.settings.microphone = SimpleNamespace(name="Replacement")
        self.complete()
        self.launch.assert_not_called()

    def test_features_are_session_settings_not_persisted_grants(self):
        panel = self.panel
        panel._navigate("settings")
        self.settings.load(replace(CATALOG, input=False, audio=False, overlay=False))
        panel._navigate("home")
        panel.start_button.command()
        self.assertFalse(panel.view.grant.audio or panel.view.grant.input or panel.view.grant.overlay)
        panel.finish("done")
        self.settings.load(CATALOG)
        panel._checked()
        self.assertTrue(all(panel._available_features().values()))
        fresh = self.build()
        self.assertTrue(all(fresh._available_features().values()))
        self.launch.assert_called_once()

    def begin_probe(self, advance=5.):
        self.now += advance
        self.panel.tick()
        self.assertEqual(len(self.pending), 1)
        self.assertTrue(self.settings.pending)

    def complete(self):
        asyncio.run(self.pending.pop())
        self.panel.tick()
        self.assertFalse(self.settings.pending)

    def test_offline_settings_remain_local_and_reconnect_without_start(self):
        prefs = self.settings
        prefs.refresh()
        mic = SimpleNamespace(name="Synthetic", endpoint_id="offline-1")
        prefs.devices = (mic,)
        panel = self.panel = self.build()
        self.assertEqual(panel.configure_button.configure.call_args.kwargs["state"], "normal")
        self.assertEqual(panel.start_button.configure.call_args.kwargs["state"], "disabled")
        panel.configure_button.command()
        self.assertEqual(panel.page, "settings")
        panel._change("language", "zh")
        panel._change("microphone", mic)
        panel._change("mapping", "scan")
        self.assertTrue(panel.zh)
        self.assertIs(prefs.microphone, mic)
        panel.authorize()
        self.launch.assert_not_called()
        self.begin_probe(0.)
        self.complete()
        self.assertEqual(panel.page, "settings")
        self.assertTrue(panel.zh)
        self.assertEqual(prefs.selected.language, "zh")
        self.assertEqual(prefs.local.mapping, "scan")
        self.assertIsNone(panel.view)
        self.probe.return_value = None
        self.begin_probe()
        self.complete()
        self.assertIsNone(prefs.catalog)
        self.assertEqual(panel.page, "settings")
        panel._change("language", "en")
        self.assertFalse(panel.zh)
        panel.start_button.command()
        self.assertEqual(panel.page, "settings")
        self.launch.assert_not_called()

    def test_start_and_probe_freeze_the_specific_local_selection(self):
        panel = self.multi_panel()
        check = self.settings.inspect
        panel._change("deployment", "B")
        asyncio.run(check())
        self.probe.assert_awaited_once_with(("A", None), warm=True)
        panel._change("deployment", "A")
        self.settings.load(CATALOG)
        panel._navigate("home")
        panel.start_button.command()
        self.launch.assert_called_once()
        selection = panel.view.selection
        self.settings.save(mapping="vk", thinking=320)
        self.settings.switch("B")
        self.assertEqual(selection.endpoint, ("A", None))
        self.assertEqual(selection.selected.thinking, CATALOG.defaults.thinking)
        self.assertEqual(selection.local.mapping, "paired")

    def test_extension_model_label_and_wake_do_not_authorize_or_switch(self):
        self.settings = ProfileSettings(self.probe, self.directory, "en", loop=object(),
                                        deployments={"lab": "LOCAL"}, deployment="lab")
        self.settings.load(replace(CATALOG, defaults=replace(CATALOG.defaults, model="LOCAL")))
        panel = self.panel = self.build(model=None)
        self.assertIn("LOCAL", text(panel.identity))
        self.windows.wake_requested.return_value = "QWEN"
        panel.tick()
        self.assertEqual(panel.expected_model, "LOCAL")
        self.launch.assert_not_called()
        windows = object.__new__(Windows)
        windows.expected_model = "LOCAL"
        windows._create = Mock(side_effect=(10, 12))
        windows._signal = Mock(return_value=True)
        windows._close = Mock()
        with patch.object(ctypes, "set_last_error", create=True), patch.object(
                ctypes, "get_last_error", return_value=183, create=True):
            with windows as owner:
                self.assertIsNone(owner)
        self.assertTrue(windows._create.call_args.args[-1].endswith(".LOCAL"))
        self.assertEqual(windows._signal.call_args_list, [call(12), call(10)])

    def test_periodic_refresh_keeps_settings_without_starting(self):
        panel = self.panel
        panel.configure_button.command()
        panel._change("thinking", 320)
        controls = panel.choices
        controls[0].configure.reset_mock()
        self.now = 4.99
        panel.tick()
        self.assertFalse(self.pending)
        self.begin_probe(.01)
        self.complete()
        self.assertEqual(panel.page, "settings")
        self.assertIs(panel.choices, controls)
        controls[0].configure.assert_not_called()
        self.assertEqual(self.settings.selected.thinking, 320)
        panel._navigate("home")
        choice = panel.microphone
        self.begin_probe()
        self.complete()
        self.assertEqual(panel.page, "home")
        self.assertEqual(panel.microphone, choice)
        self.assertTrue(panel._available_features()["audio"])
        self.assertEqual(self.probe.await_count, 2)
        self.launch.assert_not_called()

    def test_quick_start_reuses_recent_check_and_revalidates_selection(self):
        panel = self.panel
        with patch.object(self.settings, "validate", wraps=self.settings.validate) as validate:
            panel.start_button.command()
            panel.start_button.command()
            validate.assert_called_once_with()
        self.now = 7.
        panel.tick()
        self.launch.assert_called_once_with(panel.view, panel.start, loop=self.settings.loop)
        self.assertFalse(self.pending)
        self.probe.assert_not_called()

    def test_video_only_session_keeps_the_overlay_passive(self):
        panel = self.panel
        self.settings.load(replace(CATALOG, input=False, audio=False))
        panel._reload()
        panel.start_button.command()
        self.assertFalse(panel.view.grant.input)
        self.assertFalse(panel.view.grant.audio)
        self.windows.exclude.assert_any_call(panel.overlay, passive=True)

    def test_click_during_probe_never_overlaps_or_duplicates_grant(self):
        panel = self.panel
        self.probe.return_value = replace(CATALOG, input=False)
        self.settings.load(self.probe.return_value)
        self.begin_probe()
        panel.start_button.command()
        panel.start_button.command()
        self.now += 10.
        panel.tick()
        self.assertEqual(len(self.pending), 1)
        self.launch.assert_not_called()
        self.complete()
        self.launch.assert_called_once()
        self.assertTrue(panel.view.grant.audio)
        self.assertFalse(panel.view.grant.input)
        self.assertFalse(self.pending)

    def test_cold_check_back_cancels_intent_and_stale_refresh_cannot_win(self):
        self.settings.save(warm_check=False)
        panel = self.panel
        panel.start_button.command()
        panel.start_button.command()
        self.launch.assert_not_called()
        self.begin_probe(0.)
        panel.cancel.command()
        self.settings.refresh()
        panel.tick()
        self.assertEqual(len(self.pending), 1)
        self.complete()
        self.assertIsNone(self.settings.catalog)
        self.begin_probe(0.)
        self.complete()
        self.assertEqual(panel.page, "home")
        self.launch.assert_not_called()

    def test_policy_change_drops_revoked_right_requires_new_click(self):
        panel = self.panel
        self.probe.return_value = replace(CATALOG, audio=False)
        self.begin_probe()
        panel.start_button.command()
        self.complete()
        self.assertEqual(panel.page, "home")
        self.assertTrue(panel._available_features()["input"])
        self.assertFalse(panel._selection().audio)
        self.assertIn("Speech unavailable", text(panel.message))
        self.launch.assert_not_called()
        panel.start_button.command()
        self.assertFalse(panel.view.grant.audio)
        self.assertTrue(panel.view.grant.input)

    def test_delayed_ui_cannot_treat_old_reply_as_fresh_authorization(self):
        panel = self.panel
        self.begin_probe()
        panel.start_button.command()
        asyncio.run(self.pending.pop())
        self.now += 5.
        panel.tick()
        self.assertEqual(self.settings.failure, "StaleCheck")
        self.assertIsNone(self.settings.catalog)
        self.begin_probe(0.)
        self.complete()
        self.assertTrue(self.settings.warm)
        self.launch.assert_not_called()

    def test_service_unavailable_does_not_start_when_recovered(self):
        panel = self.panel
        self.probe.side_effect = TimeoutError("private address")
        self.begin_probe()
        panel.start_button.command()
        self.complete()
        self.assertIn("Retrying", text(panel.message))
        self.assertNotIn("private", text(panel.message))
        self.assertIn("Last known", text(panel.identity))
        self.probe.side_effect = None
        self.begin_probe(1.)
        self.complete()
        self.assertEqual(panel.page, "home")
        self.assertEqual(text(panel.message), "Not sharing")
        self.launch.assert_not_called()

    def test_duplicate_model_wake_and_catalog_mismatch_are_not_switches(self):
        for model, other, label, denied in (("QWEN", "DEEPSEEK", "Qwen4", "DeepSeek"),
                                             ("DEEPSEEK", "QWEN", "DeepSeek", "Qwen4")):
            self.settings.load(replace(CATALOG, defaults=replace(CATALOG.defaults, model=model)))
            panel = self.panel = self.build(model)
            self.windows.wake_requested.side_effect = [other, True]
            panel.tick()
            panel.tick()
            self.assertIn("Server model   " + label, text(panel.identity))
            self.assertIn("Did not switch to " + denied, text(panel.identity))
            self.windows.wake_requested.side_effect = None
            self.probe.return_value = replace(CATALOG, defaults=replace(CATALOG.defaults, model=other))
            self.begin_probe()
            self.complete()
            self.assertIn("does not match " + label, text(panel.message))
            panel.start_button.command()
            self.launch.assert_not_called()

    def multi_panel(self):
        self.settings = ProfileSettings(self.probe, self.directory, "en", loop=object(),
                                        deployments={"A": "QWEN", "B": "DEEPSEEK"}, deployment="A")
        self.settings.load(CATALOG)
        self.panel = self.build(model=None)
        self.panel._navigate("settings")
        return self.panel

    def test_switch_preserves_disabled_features_ignores_old_probe_and_keeps_action_choice(self):
        panel = self.multi_panel()
        panel._change("action_protocol", "short_js")
        panel._change("thinking", 384)
        self.begin_probe()
        self.settings.load(replace(CATALOG, input=False, overlay=False))
        choice = panel.destination
        choice.get.return_value = choice.values[1]
        choice.bind.call_args.args[1](SimpleNamespace(widget=choice))
        self.assertIsNone(self.settings.catalog)
        self.assertEqual(panel.expected_model, "DEEPSEEK")
        # The old coroutine was scheduled but had not started. The new route
        # can start immediately without waiting for that obsolete callback.
        retired = self.pending.pop()
        self.begin_probe(0.)
        asyncio.run(retired)
        self.probe.assert_not_awaited()
        self.assertTrue(self.settings.pending)
        self.assertIsNone(self.settings.catalog)
        self.assertIsNone(self.settings.selected)
        panel.authorize()
        self.launch.assert_not_called()
        self.probe.return_value = DesktopCatalog(
            replace(CATALOG.defaults, model="DEEPSEEK", hz=2.5), CATALOG.editable, 512,
            True, True, True, DesktopSupport(("macos",), ("short_js",)))
        self.complete()
        self.assertEqual(self.settings.selected.thinking, CATALOG.defaults.thinking)
        self.assertEqual(self.settings.selected.hz, 2.5)
        self.assertIn("platform", text(panel.message))
        self.assertEqual(self.settings.local.action_protocol, "short_js")
        self.assertFalse(any(c.values == ("Legacy (xdotool)",) for c in panel.choices))
        panel.authorize()
        self.launch.assert_not_called()
        with self.assertRaises(PermissionError):
            self.settings.validate()
        with self.assertRaises(ValueError):
            panel._change("action_protocol", "legacy")
        panel._change("deployment", "A")
        self.probe.return_value = replace(CATALOG, input=False, overlay=False)
        self.begin_probe(0.)
        self.complete()
        self.assertEqual(self.settings.selected.thinking, 384)
        self.assertEqual(self.settings.selected.hz, CATALOG.defaults.hz)
        panel._navigate("home")
        panel.start_button.command()
        self.launch.assert_called_once()
        self.assertFalse(panel.view.grant.input or panel.view.grant.audio or panel.view.grant.overlay)
        panel._change("deployment", "B")
        self.assertEqual(self.settings.deployment, "A")

    def test_offline_mismatch_and_platform_denial_leave_only_explicit_switch_available(self):
        panel = self.multi_panel()
        panel._change("deployment", "B")
        self.probe.side_effect = OSError("offline")
        self.begin_probe(0.)
        self.complete()
        panel._navigate("home")
        panel.configure_button.command()
        self.assertEqual(panel.page, "settings")
        self.assertEqual(panel.destination.configure.call_args.kwargs["state"], "readonly")
        self.probe.side_effect = None
        self.begin_probe()
        self.complete()
        self.assertIn("does not match DeepSeek", text(panel.message))
        with self.assertRaises(PermissionError):
            self.settings.validate()
        panel.authorize()
        panel._change("deployment", "A")
        self.probe.return_value = DesktopCatalog(
            CATALOG.defaults, CATALOG.editable, 512, True, True, True,
            DesktopSupport(("macos", "linux"), ("short_js",)))
        self.begin_probe(0.)
        self.complete()
        self.assertIn("platform", text(panel.message))
        panel.authorize()
        self.launch.assert_not_called()

    def test_action_system_is_local_bilingual_and_cannot_change_a_running_grant(self):
        panel = self.panel
        panel.configure_button.command()
        self.assertEqual(self.settings.local.action_protocol, "short_js")
        self.assertNotIn("Action system", [c.kwargs.get("text") for c in self.ttk.Label.call_args_list])
        panel._change("language", "zh")
        self.assertNotIn("动作系统", [c.kwargs.get("text") for c in self.ttk.Label.call_args_list])
        reopened = ProfileSettings(None, self.directory, "en")
        self.assertEqual(reopened.local.action_protocol, "short_js")
        self.assertFalse(self.settings.store.model_path(self.settings.selected.model).exists())
        self.settings.save(thinking=256)
        self.assertNotIn("action_protocol", self.settings.store.model_path(self.settings.selected.model).read_text())
        for invalid in ("legacy", "js", "unknown", None, []):
            with self.assertRaises(ValueError):
                self.settings.save(action_protocol=invalid)
        self.launch.assert_not_called()
        self.settings.load(replace(CATALOG, input=False, audio=False, overlay=False))
        panel._navigate("home")
        panel.start_button.command()
        self.assertNotIn("xdotool", text(panel.identity))
        grant = panel.view.grant
        self.assertFalse(grant.audio or grant.input or grant.overlay)
        panel._change("action_protocol", "legacy")
        self.assertEqual(self.settings.local.action_protocol, "short_js")

    def test_game_and_cross_screen_preferences_do_not_persist_rights(self):
        panel = self.panel
        panel.configure_button.command()
        self.assertTrue(self.settings.local.game_mode)
        self.assertFalse(self.settings.local.cross_screen_marks)
        labels = [c.kwargs.get("text") for c in self.ttk.Label.call_args_list]
        self.assertIn("Game mode (FPS on full desktop)", labels)
        self.assertNotIn("Cross-display marks", labels)
        panel._change("game_mode", False)
        panel._change("cross_screen_marks", True)
        reopened = ProfileSettings(None, self.directory, "en")
        self.assertFalse(reopened.local.game_mode)
        self.assertTrue(reopened.local.cross_screen_marks)
        with self.assertRaises(ValueError):
            LocalOptions(game_mode=1)
        panel._navigate("home")
        with patch("client.app.windows._panel.CanvasLayer") as layer:
            panel.start_button.command()
            self.assertTrue(layer.call_args.kwargs["cross_screen"])

    def test_recording_preference_is_local_and_only_binds_the_authorized_canvas(self):
        panel = self.panel
        panel.configure_button.command()
        self.settings.save(record_overlay=False)
        self.assertFalse(ProfileSettings(None, self.directory, "en").local.record_overlay)
        with self.assertRaises(ValueError):
            self.settings.save(record_overlay=1)
        self.settings.save(record_overlay=True)
        self.settings.layout = lambda: (BOUNDS,)
        self.settings.load(CATALOG)
        self.assertTrue(ProfileSettings(None, self.directory, "en").local.record_overlay)
        self.assertFalse(hasattr(self.settings.selected, "record_overlay"))
        self.assertIsNone(self.settings.validate().overlay_handle)
        panel._navigate("home")
        with patch("client.app.windows._panel.CanvasLayer") as layer:
            layer.return_value.hwnd = 912381
            panel.start_button.command()
        self.assertTrue(panel.view.grant.overlay)
        self.assertEqual(panel.view.selection.overlay_handle, 912381)
        self.assertNotIn("912381", repr(panel.view.selection))
        self.assertIsNone(self.settings.validate().overlay_handle)
        panel.view.update(video="live")
        self.windows.recordable.return_value = False
        panel.render()
        self.assertIn("hidden from recorders", text(panel.indicator))
        self.windows.recordable.return_value = True
        panel.render()
        self.assertIn("visible to recorders", text(panel.indicator))
        self.windows.recordable.assert_called_with(912381)

    def test_recording_opt_in_does_not_authorize_overlay(self):
        self.settings.save(record_overlay=True)
        self.settings.load(replace(CATALOG, overlay=False))
        self.panel.start_button.command()
        self.assertFalse(self.panel.view.grant.overlay)
        self.assertIsNone(self.panel.view.selection.overlay_handle)
        self.assertIsNone(self.panel.layer)

    def test_pinned_offer_requires_deployment_and_user_consent(self):
        for configured in (False, True):
            for checked in (False, True):
                panel = self.build(pin=configured)
                self.settings.load(replace(CATALOG, overlay=checked))
                with patch("client.app.windows._panel.CanvasLayer") as layer:
                    panel.start_button.command()
                    self.assertEqual(layer.called, checked)
                offer = desktop_offer(panel.view.grant, (BOUNDS,), OPTIONS,
                                      persistent_marks=panel.persistent_marks)
                actions = Endpoint.from_offer(offer, scale="fixed").actions
                self.assertEqual(actions.persistent_marks, configured and checked)
                self.assertFalse(actions.model_captions)
                self.assertEqual(actions.visual_replies, checked)

    def test_close_drains_the_controller_view_once_without_restarting_preflight(self):
        panel = self.panel
        panel.start_button.command()
        panel.start_button.command()
        self.launch.assert_called_once()
        self.assertIs(panel.view, panel.sessions.active)
        revoke = Mock()
        panel.view.bind(revoke)
        with patch.object(self.settings, "refresh") as refresh:
            panel.close()
            panel.close()
            revoke.assert_called_once_with("revoke")
            self.assertTrue(panel.closing and panel.sessions.closed)
            with self.assertRaises(RuntimeError):
                panel.sessions.retire(panel.view)
            panel.view._finish("")  # The synthetic worker has now actually stopped.
            panel.tick()
            self.assertIsNone(panel.sessions.active)
            self.assertIsNone(panel.view)
            refresh.assert_not_called()

    def test_close_retires_scheduled_preflight_before_it_can_open_connections(self):
        self.begin_probe()
        self.panel.close()
        self.panel.close()
        asyncio.run(self.pending.pop())
        self.panel.tick()
        self.assertFalse(self.settings.pending)
        self.probe.assert_not_awaited()
        self.launch.assert_not_called()
        self.root.quit.assert_called_once()

    def test_overlay_failure_downgrades_only_overlay(self):
        panel = self.panel

        def unavailable(*args, **kwargs):
            raise OSError("synthetic failure")

        with patch("client.app.windows._panel.CanvasLayer", side_effect=unavailable):
            panel.start_button.command()
        self.launch.assert_called_once()
        self.assertFalse(panel.view.grant.overlay)

    def test_no_profile_save_is_needed_to_revoke_a_launched_worker(self):
        panel = self.panel
        with patch.object(self.settings.store, "save_choices", side_effect=AssertionError):
            panel.start_button.command()
        self.launch.assert_called_once()
        local = Mock()
        panel.view.bind(local)
        panel.close()
        local.assert_called_once_with("revoke")

    def test_optional_layer_failure_removes_offer_preserves_taskbar_and_stop(self):
        panel = self.panel
        with patch("client.app.windows._panel.CanvasLayer", side_effect=OSError("private detail")):
            panel.start_button.command()
        self.assertTrue(panel.display_failed)
        self.launch.assert_called_once()
        self.assertTrue(panel.view.grant.input and panel.view.grant.audio)
        self.assertFalse(panel.view.grant.overlay)
        self.assertIn("Drawing stopped", text(panel.message))
        self.assertNotIn("private", text(panel.message))
        self.assertIn("taskbar", text(panel.message))
        self.root.iconify.assert_called_once()
        panel.end.pack.assert_called_once()
        local = Mock()
        panel.view.bind(local)
        panel.end.command()
        panel.end.command()
        local.assert_called_once_with("revoke")

    def test_last_reason_survives_refresh_and_never_shows_raw_details(self):
        for reason, expected in (("local", "locally"), ("remote", "peer disconnected"),
                                 ("connection", "Connection lost"), ("queue", "queue full"),
                                 ("timeout", "timed out"), ("video", "Video stream"),
                                 ("audio", "Audio stream")):
            panel = self.panel
            panel.start_button.command()
            panel.view.update(end_reason=reason)
            panel.view.update(end_reason="connection" if reason == "local" else "local")
            panel.view._finish("sensitive detail")
            panel.tick()
            self.begin_probe(0.)
            self.complete()
            self.assertIn(expected, text(panel.history))
            self.assertNotIn("sensitive", text(panel.history))
            self.assertEqual(text(panel.message), "Not sharing")
            self.assertEqual(panel.page, "home")


class Facts(unittest.TestCase):
    def test_resume_hint_requires_live_video_in_both_languages(self):
        view = SessionView(GRANT)
        for zh in (True, False):
            for video in ("recovering", "ended", "live"):
                view.update(video=video, paused=True, voice_notice="saved")
                facts, details = _summary(zh, GRANT, view.snapshot(), 0)
                self.assertEqual("F9" in facts, video == "live")
                self.assertEqual("F9" in details, video == "live")
                if video == "ended":
                    self.assertIn("重新共享" if zh else "restart sharing", facts)

    def test_device_reason_visible_in_both_languages(self):
        view = SessionView(GRANT)
        view.update(input_issue="failed", input_reason="physical modifier held")
        self.assertIn("修饰键正被占用", _summary(True, GRANT, view.snapshot(), 0)[1])
        self.assertIn("physical modifier held", _summary(False, GRANT, view.snapshot(), 0)[1])
    def test_ambient_level_listening_final_receipt_and_no_mic(self):
        view = SessionView(GRANT)
        view.update(video="minimized", audio="live", level=0,
                    voice_notice="listening", speech_tail="synthetic")
        facts, stats = _summary(True, GRANT, view.snapshot(), 0)
        self.assertIn("最小化", facts)
        self.assertIn("音量 0%", facts)
        self.assertIn("识别中", stats)
        self.assertNotIn("模型采用", stats)
        view.update(level=100, voice_notice="final", speech_tail="synthetic")
        for invalid in (False, -1, 101, 98.):
            view.update(level=invalid)
        view.speech_ack(SpeechAck(GRANT.scope, "a", 1, "request", 1, 2, False))
        facts, stats = _summary(False, GRANT, view.snapshot(), 1)
        self.assertIn("Level 100%", facts)
        self.assertIn("Heard", stats)
        self.assertIn("Turn receipt", stats)
        view.update(audio="off", level=70)
        self.assertIsNone(view.snapshot().level)
        muted = SessionView(replace(GRANT, audio=False, input=False))
        muted.update(level=90, voice_notice="listening", speech_tail="ignored")
        facts, stats = _summary(False, muted.grant, muted.snapshot(), 1)
        self.assertIn("View only", facts)
        active = SessionView(replace(GRANT, audio=False, input=True))
        permissions, _ = _summary(False, active.grant, active.snapshot(), 1)
        self.assertNotIn("View only", permissions)
        self.assertIn("Input allowed", permissions)
        self.assertIn("No voice input", permissions)
        self.assertNotIn("Level", facts)
        self.assertNotIn("ignored", stats)

    def test_duplicate_instance_signals_model_and_generic_wake(self):
        windows = object.__new__(Windows)
        windows.expected_model = "DEEPSEEK"
        windows._create = Mock(side_effect=(10, 12))
        windows._signal = Mock(return_value=True)
        windows._close = Mock()
        with patch.object(ctypes, "set_last_error", create=True), patch.object(
                ctypes, "get_last_error", return_value=183, create=True):
            with windows as owner:
                self.assertIsNone(owner)
        self.assertEqual([item.args[-1] for item in windows._create.call_args_list],
                         [r"Local\skydivelight.Panel.Wake", r"Local\skydivelight.Panel.Wake.DEEPSEEK"])
        self.assertEqual(windows._signal.call_args_list, [call(12), call(10)])
        self.assertEqual(windows._close.call_args_list, [call(12), call(10)])
        windows._models = {"QWEN": 11, "DEEPSEEK": 12}
        windows._wait = lambda handle, delay: 0 if handle in (10, 12) else 258
        self.assertEqual(windows.wake_requested(), "DEEPSEEK")
