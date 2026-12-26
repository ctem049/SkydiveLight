"""No system prompts or permission changes."""
from importlib.util import find_spec
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from client.app.macos.language import Interface

HAS_PYOBJC = sys.platform == "darwin" and all(find_spec(m) for m in ("AppKit", "Quartz", "objc"))
if HAS_PYOBJC:
    from client.app.macos import access


@unittest.skipUnless(HAS_PYOBJC, "requires the macOS PyObjC extra")
class AccessTests(unittest.TestCase):
    def test_edit_address_cancels_late_probe_and_switch_rechecks_before_sharing(self):
        from client.app.macos.panel import Panel
        from deployment.macos.connection import ConnectionManager
        from tests.macos.test_session import CATALOG

        owner = Panel.alloc().init()
        owner.ui = Interface("zh")
        for name in ("model", "address", "route", "protocol", "status", "detail", "info", "scale",
                     "start", "pause", "stop", "overlay", "input", "paste", "mic", "tray",
                     "remember", "openButton", "options", "refresh", "inspectButton", "keys"):
            setattr(owner, name, Mock())
        owner.saved = Mock()
        owner.choices = [owner.address, owner.model]
        owner.direct_mode = True
        owner.view = owner.config_path = None
        owner.targets, owner.routes = [], [None]
        owner.route.indexOfSelectedItem.return_value = 0
        owner.model.indexOfSelectedItem.return_value = 1
        owner.protocol.titleOfSelectedItem.return_value = "short_js"
        owner.address.stringValue.return_value = "gpu.example"
        owner.manager = ConnectionManager.direct(Path(self.enterContext(TemporaryDirectory())))
        owner.loop = Mock()
        owner.catalog = CATALOG
        owner.probe = owner.requested_model = None
        owner.show_models(("QWEN", "DEEPSEEK"), "QWEN")
        owner.model.setEnabled_.assert_called_with(True)
        owner.set_busy(True)
        owner.model.setEnabled_.assert_called_with(False)
        owner.address.setEnabled_.assert_called_with(False)
        owner.set_busy(False)

        def submit(coro, loop):
            coro.close()
            return Mock()

        with patch("asyncio.run_coroutine_threadsafe", side_effect=submit):
            owner.modelChanged_(owner.model)
            self.assertEqual(owner.connection[1].authority, "gpu.example:7443")
            self.assertEqual(owner.connection[3], "DEEPSEEK")
            self.assertIsNone(owner.catalog)
            owner.start.setEnabled_.assert_called_with(False)
            pending = owner.probe
            owner.controlTextDidChange_(Mock(object=Mock(return_value=owner.address)))
            pending.cancel.assert_called_once_with()
            self.assertIsNone(owner.probe)
            self.assertIsNone(owner.connection)
            self.assertIsNone(owner.requested_model)
            owner.model.setEnabled_.assert_called_with(False)
            owner.address.stringValue.return_value = "https://wrong.example"
            owner.inspect_(None)
            self.assertIsNone(owner.probe)
            self.assertIn("有效", owner.info.setStringValue_.call_args.args[0])

    def test_copy_reset_command(self):
        window = access.AccessWindow.alloc().init()
        window.ui = Interface("zh")
        window.note = Mock()
        with patch.object(access.A, "NSPasteboard") as pasteboard:
            board = pasteboard.generalPasteboard.return_value
            window.copyCommand_(None)
            board.clearContents.assert_called_once_with()
            board.setString_forType_.assert_called_once_with(
                "tccutil reset All org.skydivelight.desktop", access.A.NSPasteboardTypeString)

    def test_stop_rechecks_only_after_retiring_the_session(self):
        from client.app.macos import panel
        from client.app._session import Phase, Status

        for click, reason, quitting, error, expected in (
                (True, "", False, "", True), (False, "local", False, "", True),
                (True, "local", True, "", False), (True, "local", False, "RevokeError", False),
                (False, "connection", False, "ConnectionError", False)):
            with self.subTest(click=click, reason=reason, quitting=quitting, error=error):
                owner = Mock(view=Mock(), layer=None, quitting=quitting, stop_requested=False, probe=None)
                owner.finish.side_effect = lambda *a, **kw: panel.Panel.finish(owner, *a, **kw)
                owner.remember.state.return_value = 1
                view = owner.view
                if click:
                    panel.Panel.stop_(owner, None)
                    view.stop.assert_called_once_with()
                    owner.inspect_.assert_not_called()
                view.snapshot.return_value = Status(phase=Phase.CLOSED, end_reason=reason, error=error)
                with patch.object(panel.A, "NSApp"):
                    panel.Panel.tick_(owner, None)
                    panel.Panel.tick_(owner, None)
                owner.controller.retire.assert_called_once_with(view)
                self.assertIsNone(owner.view)
                self.assertEqual(owner.inspect_.call_count, int(expected))
                self.assertEqual(owner.refresh_.call_count, int(expected))
                owner.controller.begin.assert_not_called()

    def test_restored_settings_do_not_restore_permissions_or_start(self):
        from dataclasses import replace
        from client.app.macos.choices import Choices
        from client.app.macos.panel import Panel
        from tests.macos.test_session import CATALOG, TARGET

        root = Path(self.enterContext(TemporaryDirectory()))
        owner = Panel.alloc().init()
        owner.ui = Interface("zh")
        for name in ("route", "protocol", "model", "target", "device", "scale", "remember", "input",
                     "mic", "overlay", "paste", "start", "status", "info", "detail", "inspectButton", "options"):
            setattr(owner, name, Mock())
        owner.config_path = root / "client.toml"
        owner.config_path.write_text("[client]")
        owner.config_digest = sha256(owner.config_path.read_bytes()).hexdigest()
        owner.routes, owner.targets, owner.mics = [None], [TARGET], [("mic-id", "Mic")]
        for menu in (owner.route, owner.target, owner.device):
            menu.indexOfSelectedItem.return_value = 0
        owner.protocol.titleOfSelectedItem.return_value = "short_js"
        owner.scale.titleOfSelectedItem.return_value = "1/1"
        owner.scale.numberOfItems.return_value = 1
        owner.catalog = catalog = replace(CATALOG, audio=True)
        owner.preferences = replace(catalog.defaults, hz=2.5)
        owner.overlay_choice = None
        location = Mock()
        owner.manager = Mock(checked_peer="original", app={"allow_overlay": True}, models=(),
                             routes={None: Mock(location=location, model=None)})
        owner.connection = (None, location, "short_js", None)
        owner.requested_model = owner.view = None
        owner.direct_mode = False
        owner.remember.state.return_value = 1
        boxes = (owner.input, owner.mic, owner.overlay, owner.paste)
        for box in boxes:
            box.state.return_value = int(box is not owner.overlay)
            box.isEnabled.return_value = True
        owner.saved = Choices(root / "choices.json")
        owner.save_choices()
        owner.saved = Choices(owner.saved.path)
        owner.catalog = owner.preferences = None
        owner.probe = Mock()
        owner.probe.result.return_value = catalog
        owner.controller = Mock()
        owner.ready()
        owner.controller.begin.assert_not_called()
        self.assertEqual(owner.preferences.hz, catalog.defaults.hz)
        for box, state in zip(boxes, (0, 0, 1, 0)):
            box.setState_.assert_called_with(state)

    def test_overlay_default_and_manual_opt_out(self):
        from client.app.macos.panel import Panel
        from deployment.macos.connection import ConnectionManager
        from tests.macos.test_session import CATALOG

        owner = Panel.alloc().init()
        owner.ui = Interface("zh")
        for name in ("overlay", "input", "mic", "paste", "start", "scale", "target", "remember"):
            setattr(owner, name, Mock())
        owner.manager = ConnectionManager({"client": {"platform": "macos"}})
        owner.targets, owner.mics = [Mock(maps=[])], []
        owner.target.indexOfSelectedItem.return_value = 0
        owner.catalog, owner.preferences = CATALOG, CATALOG.defaults
        owner.overlay_choice = None
        owner.remember.state.return_value = 0
        owner.scale.numberOfItems.return_value = 1
        with patch("client.app.macos.panel.valid_scales", return_value=["1/1"]):
            owner.targetChanged_(None)
            owner.overlay.setEnabled_.assert_called_with(True)
            owner.overlay.setState_.assert_called_with(1)
            for box in (owner.input, owner.paste):
                box.setState_.assert_called_with(0)
            owner.overlay.state.return_value = 0
            owner.permission_(owner.overlay)
            owner.targetChanged_(owner.target)
            owner.overlay.setState_.assert_called_with(0)
            owner.overlay_choice = None
            for local, remote in ((False, True), (True, False)):
                owner.manager = ConnectionManager({"client": {"platform": "macos", "allow_overlay": local}})
                owner.catalog = Mock(defaults=CATALOG.defaults, editable=(), overlay=remote)
                owner.targetChanged_(None)
                owner.overlay.setEnabled_.assert_called_with(False)
                owner.overlay.setState_.assert_called_with(0)

    def test_refresh_after_target_loss_requires_a_new_selection(self):
        from client.app.macos import panel
        from client.platform.macos.geometry import Surface, Target
        from tests.macos.test_session import CATALOG, DISPLAY

        owner = panel.Panel.alloc().init()
        owner.ui = Interface("zh")
        for key in ("target", "device", "input", "mic", "overlay", "paste", "start", "scale", "status"):
            setattr(owner, key, Mock())
        owner.view = owner.overlay_choice = None
        owner.catalog = CATALOG
        owner.preferences = CATALOG.defaults
        owner.manager = Mock(target=None, app={"allow_overlay": True})
        owner.targets = [Target("window", (Surface(12, 34, (0, 0, 800, 600), 1),))]
        owner.target.indexOfSelectedItem.return_value = 0
        owner.scale.numberOfItems.return_value = 0
        with patch.object(panel, "Q"), patch.object(panel, "windows", return_value=()), \
                patch.object(panel, "displays", return_value=(DISPLAY,)), \
                patch.object(panel, "microphones", return_value=()):
            owner.refresh_(None)
            owner.start.setEnabled_.assert_called_with(False)
            owner.target.selectItem_.assert_called_with(None)
            owner.target.indexOfSelectedItem.return_value = -1
            owner.refresh_(None)
            self.assertTrue(owner.target_missing)
            self.assertEqual(owner.target.selectItem_.call_count, 2)
            self.assertEqual([t.kind for t in owner.targets], ["display", "desktop"])
            owner.remember = Mock()
            owner.remember.state.return_value = 0
            owner.target.indexOfSelectedItem.return_value = 0
            owner.scale.numberOfItems.return_value = 1
            owner.targetChanged_(owner.target)
            self.assertFalse(owner.target_missing)
            owner.start.setEnabled_.assert_called_with(True)

    def test_start_requires_current_target_and_screen_recording_only(self):
        from client.app.macos import panel
        from tests.macos.test_session import CATALOG

        owner = Mock(probe=None, view=None, routes=[None], targets=[Mock()], catalog=CATALOG, target_missing=False,
                     model_ids=["QWEN"], preferences=CATALOG.defaults)
        owner.ui = Interface("zh")
        owner.connection = (None, Mock(authority="gpu:7443"), "short_js", None)
        owner.address.stringValue.return_value = "gpu:7443"
        owner.route.indexOfSelectedItem.return_value = owner.model.indexOfSelectedItem.return_value = 0
        owner.protocol.titleOfSelectedItem.return_value = "short_js"
        owner.scale.titleOfSelectedItem.return_value = "1/1"
        for choice in (owner.input, owner.mic, owner.overlay, owner.paste):
            choice.state.return_value = 0
        with patch.object(panel.A, "NSAlert") as alert, patch.object(panel, "Q") as quartz:
            owner.target.indexOfSelectedItem.return_value = -1
            panel.Panel.begin_(owner, None)
            owner.controller.begin.assert_not_called()
            owner.target.indexOfSelectedItem.return_value = 0
            quartz.CGPreflightScreenCaptureAccess.return_value = False
            panel.Panel.begin_(owner, None)
            owner.controller.begin.assert_not_called()
            quartz.CGPreflightScreenCaptureAccess.return_value = True
            owner.target_missing = True
            panel.Panel.begin_(owner, None)
            owner.controller.begin.assert_not_called()
            owner.target_missing = False
            owner.input.state.return_value = 1
            owner.targets[0].requires_focus = True
            with patch.object(panel, "native") as api:
                api().skydivelight_accessibility.return_value = 0
                panel.Panel.begin_(owner, None)
                owner.controller.begin.assert_not_called()
                api().skydivelight_accessibility.assert_called_once_with(0)
                owner.input.state.return_value = 0
                owner.mic.state.return_value = 1
                owner.mics = [("mic", "Test")]
                owner.device.indexOfSelectedItem.return_value = 0
                api().skydivelight_audio_permission.return_value = 0
                panel.Panel.begin_(owner, None)
                owner.controller.begin.assert_not_called()
                api().skydivelight_audio_permission.assert_called_once_with(0)
                owner.mic.state.return_value = 0
            panel.Panel.begin_(owner, None)
            owner.controller.begin.assert_called_once()
            kwargs = owner.controller.begin.call_args.kwargs
            self.assertIs(kwargs["target"], owner.targets[0])
            self.assertFalse(kwargs["input"] or kwargs["microphone"] or kwargs["overlay"] or kwargs["paste"])
            alert.alloc.assert_not_called()
            quartz.CGRequestScreenCaptureAccess.assert_not_called()

    def test_status_only_reads(self):
        with patch.object(access, "Q") as quartz, patch.object(access, "native") as api:
            quartz.CGPreflightScreenCaptureAccess.return_value = True
            quartz.CGPreflightPostEventAccess.return_value = False
            quartz.CGPreflightListenEventAccess.side_effect = OSError
            for status, title in enumerate(("未请求", "受限制", "已拒绝", "已授权")):
                api().skydivelight_audio_status.return_value = status
                self.assertEqual(access.statuses(), ("已授权", "未授权", "检查失败", title))
            for fn in (quartz.CGRequestScreenCaptureAccess, quartz.CGRequestPostEventAccess,
                       quartz.CGRequestListenEventAccess, api().skydivelight_audio_permission):
                fn.assert_not_called()

    def test_only_request_selected_item(self):
        with patch.object(access, "Q") as quartz, patch.object(access, "native") as api:
            quartz.CGPreflightPostEventAccess.return_value = False
            api().skydivelight_accessibility.return_value = 1
            for i, fn in enumerate((quartz.CGRequestScreenCaptureAccess, quartz.CGRequestPostEventAccess,
                                    quartz.CGRequestListenEventAccess, api().skydivelight_audio_permission)):
                access.request(i)
                fn.assert_called_once_with(*([1] if i == 3 else []))
            self.assertEqual(len(quartz.mock_calls), 4)

    def test_posting_alone_does_not_authorize_focus_checks(self):
        with patch.object(access, "Q") as quartz, patch.object(access, "native") as api:
            quartz.CGPreflightPostEventAccess.return_value = True
            trusted = api().skydivelight_accessibility
            trusted.return_value = 0
            self.assertEqual(access.statuses()[1], "仅键鼠")
            trusted.assert_called_once_with(0)
            access.request(1)
            trusted.assert_called_with(1)
            quartz.CGRequestPostEventAccess.assert_not_called()
            trusted.return_value = 1
            self.assertEqual(access.statuses()[1], "已授权")
            access.request(1)
            trusted.assert_called_with(0)
            quartz.CGRequestPostEventAccess.assert_not_called()

    def test_settings_destination_and_fallback(self):
        workspace = Mock()
        with patch.object(access, "A", NSWorkspace=Mock(), NSURL=access.A.NSURL) as app:
            app.NSWorkspace.sharedWorkspace.return_value = workspace
            for index, key in enumerate(("ScreenCapture", "Accessibility", "ListenEvent", "Microphone")):
                self.assertTrue(access.open_settings(index))
                url = workspace.openURL_.call_args.args[0]
                self.assertTrue(str(url.absoluteString()).endswith("?Privacy_" + key))
            workspace.openURL_.side_effect = [False, True]
            self.assertTrue(access.open_settings(0))
            self.assertTrue(str(workspace.openURL_.call_args.args[0].absoluteString()).endswith("?Privacy"))
