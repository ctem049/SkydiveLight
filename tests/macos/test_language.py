"""Interface choices never alter session preferences, grants or system languages."""
from dataclasses import replace
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from client.app.macos.language import Interface, PREFERENCE, preference, resolve, save_preference


class LanguageTests(unittest.TestCase):
    def test_first_preferred_language_and_fallback(self):
        for tag in ("zh", "zh-Hans-CN", "zh-Hant-HK", "zh_TW"):
            self.assertEqual(resolve("system", [tag, "en"]), "zh")
        for languages in (["en-HK", "zh-Hans"], ["fr-CA"], []):
            self.assertEqual(resolve("system", languages), "en")
        self.assertEqual(resolve("en", ["zh-CN"]), "en")
        self.assertEqual(resolve("zh", ["en"]), "zh")

    def test_defaults_to_english_and_preserves_explicit_system_choice(self):
        data = {PREFERENCE: "invalid"}
        defaults = Mock()
        defaults.stringForKey_.side_effect = data.get
        defaults.setObject_forKey_.side_effect = lambda value, key: data.update({key: value})
        defaults.removeObjectForKey_.side_effect = data.pop
        self.assertEqual(preference(defaults), "en")
        for value in ("zh", "en", "system"):
            save_preference(defaults, value)
            self.assertEqual(preference(defaults), value)
        self.assertEqual(data, {PREFERENCE: "system"})

    def test_first_launch_only_reads_the_current_interface_key(self):
        defaults = Mock()
        defaults.stringForKey_.return_value = None
        self.assertEqual(preference(defaults), "en")
        defaults.stringForKey_.assert_called_once_with(PREFERENCE)
        defaults.persistentDomainForName_.assert_not_called()
        defaults.setObject_forKey_.assert_not_called()

    def test_latest_message_is_retranslated(self):
        ui, setter = Interface("zh"), Mock()
        ui.bind(setter, "未连接", "Disconnected")
        ui.bind(setter, "连接检查通过", "Connection verified")
        ui.switch("en")
        setter.assert_called_with("Connection verified")
        ui.switch("zh")
        setter.assert_called_with("连接检查通过")

    def test_diagnostics_follow_the_interface(self):
        from client.app.macos.session import MacSessionView
        from tests.macos.test_backend import GRANT

        view = MacSessionView(replace(GRANT, input=True))
        view.update(video="StreamStartError", input_issue="partial", input_reason="pointer outside authorized area")
        ui = Interface("en")
        self.assertIn("Screen Recording", view.video_message(ui))
        self.assertIn("pointer outside authorized area", view.input_detail(view.snapshot(), ui))
        ui.switch("zh")
        self.assertIn("屏幕录制", view.video_message(ui))
        self.assertIn("动作部分完成", view.input_detail(view.snapshot(), ui))


@unittest.skipUnless(sys.platform == "darwin" and os.getenv("SKYDIVELIGHT_TEST_MAC_UI") == "1",
                     "opt in to AppKit windows with simulated devices")
class LanguageWindows(unittest.TestCase):
    def test_startup_error_requires_a_config_or_explicit_direct_entry(self):
        import AppKit as A
        from client.app.macos import panel
        from client.app.macos.choices import Choices
        from deployment.macos.connection import ConnectionManager
        from deployment.macos.skydivelight import read_config

        A.NSApplication.sharedApplication().finishLaunching()
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "client.toml"
        path.write_text('rtc = "bad"')
        self.enterContext(patch.object(panel, "Choices", return_value=Choices(folder / "choices.json")))
        self.enterContext(patch.object(panel, "displays", return_value=()))
        self.enterContext(patch.object(panel, "microphones", return_value=()))
        self.enterContext(patch.object(panel, "Q")).CGPreflightScreenCaptureAccess.return_value = False
        defaults = self.enterContext(patch.object(A, "NSUserDefaults")).standardUserDefaults.return_value
        defaults.stringForKey_.return_value = "en"
        owner = panel.Panel.alloc().init()
        owner.setup(None, None, ConnectionManager, read_config, path)
        self.addCleanup(A.NSNotificationCenter.defaultCenter().removeObserver_, owner)
        self.addCleanup(A.NSStatusBar.systemStatusBar().removeStatusItem_, owner.tray)
        self.addCleanup(owner.window.orderOut_, None)
        self.addCleanup(owner.timer.invalidate)
        self.assertIn("Invalid configuration", owner.info.stringValue())
        self.assertFalse(owner.direct_mode)
        self.assertIsNone(owner.manager)
        self.assertIsNone(owner.probe)
        self.assertFalse(owner.start.isEnabled())
        self.assertFalse(owner.inspectButton.isEnabled())
        self.assertTrue(owner.openButton.isEnabled())
        self.assertFalse(owner.directButton.isHidden())
        path.write_text('[client]\nplatform="macos"\n[network]\nurl="localhost:7443"')
        owner.configure(None, path)
        self.assertEqual(owner.config_path, path)
        self.assertTrue(owner.inspectButton.isEnabled())
        owner.configure(None, folder)
        self.assertIn("Cannot read", owner.info.stringValue())
        self.assertIsNone(owner.manager)
        owner.direct_(None)
        self.assertTrue(owner.direct_mode)
        self.assertTrue(owner.inspectButton.isEnabled())
        self.assertIsNone(owner.probe)

    def test_globe_and_menu_preserve_choices_and_update_permissions(self):
        import AppKit as A
        from client.app._session import Status
        from client.app.macos import access, panel
        from client.app.macos.choices import Choices
        from deployment.macos.connection import ConnectionManager
        from tests.macos.test_session import CATALOG, DISPLAY

        app = A.NSApplication.sharedApplication()
        app.finishLaunching()
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(panel, "Choices", return_value=Choices(folder / "choices.json")))
        self.enterContext(patch.object(panel, "displays", return_value=(replace(DISPLAY, main=True),)))
        self.enterContext(patch.object(panel, "microphones", return_value=()))
        self.enterContext(patch.object(panel, "Q")).CGPreflightScreenCaptureAccess.return_value = False
        checks = self.enterContext(patch.object(access, "statuses",
                                               return_value=(access.READY, access.PARTIAL, access.PENDING, "未请求")))
        locale = self.enterContext(patch.object(A, "NSLocale"))
        locale.preferredLanguages.return_value = ["zh-Hans"]
        defaults = self.enterContext(patch.object(A, "NSUserDefaults")).standardUserDefaults.return_value
        defaults.stringForKey_.return_value = "system"
        owner = panel.Panel.alloc().init()
        owner.setup(None, None, ConnectionManager, None)
        self.addCleanup(A.NSNotificationCenter.defaultCenter().removeObserver_, owner)
        self.addCleanup(A.NSStatusBar.systemStatusBar().removeStatusItem_, owner.tray)
        self.addCleanup(owner.window.orderOut_, None)
        self.addCleanup(owner.timer.invalidate)
        owner.showAccess_(None)
        self.addCleanup(owner.access_window.window.orderOut_, None)
        self.assertEqual(owner.start.title(), "开始会话")
        owner.address.setStringValue_("test.example")
        owner.preferences = CATALOG.defaults
        owner.target.selectItemAtIndex_(1)
        owner.overlay.setState_(1)
        owner.languageButton.menu().performActionForItemAtIndex_(3)
        defaults.setObject_forKey_.assert_called_once_with("en", PREFERENCE)
        owner.localeChanged_(None)
        self.assertEqual(owner.start.title(), "Start Session")
        self.assertEqual(owner.model.titleOfSelectedItem(), "Server default")
        self.assertIn("Entire desktop", owner.target.titleOfSelectedItem())
        self.assertEqual(owner.access_window.rows[0][0].stringValue(), "Granted")
        self.assertEqual(owner.access_window.rows[1][0].stringValue(), "Input only")
        self.assertEqual(app.mainMenu().itemAtIndex_(1).title(), "Edit")
        menu = owner.tray.menu().itemWithTitle_("Interface Language").submenu()
        self.assertEqual(menu.itemWithTitle_("English").state(), 1)
        menu.performActionForItemAtIndex_(0)
        defaults.setObject_forKey_.assert_called_with("system", PREFERENCE)
        self.assertEqual(owner.start.title(), "开始会话")
        self.assertEqual(owner.access_window.rows[0][0].stringValue(), "已授权")
        locale.preferredLanguages.return_value = ["en-GB"]
        A.NSNotificationCenter.defaultCenter().postNotificationName_object_(A.NSCurrentLocaleDidChangeNotification, None)
        self.assertEqual(owner.start.title(), "Start Session")
        self.assertEqual(owner.target.indexOfSelectedItem(), 1)
        self.assertEqual(owner.overlay.state(), 1)
        self.assertEqual(owner.address.stringValue(), "test.example")
        self.assertIs(owner.preferences, CATALOG.defaults)
        owner.catalog = CATALOG
        with patch.object(A, "NSAlert") as alert:
            dialog = alert.alloc.return_value.init.return_value
            dialog.runModal.return_value = A.NSAlertSecondButtonReturn
            owner.settings_(None)
            dialog.setMessageText_.assert_called_once_with("Session Settings")
            form, = dialog.setAccessoryView_.call_args.args
            menus = [item for item in form.subviews() if isinstance(item, A.NSPopUpButton)]
            self.assertEqual(menus[0].titleOfSelectedItem(), "Chinese")
            self.assertIn("Default", menus[1].titleOfSelectedItem())

        owner.view = Mock()
        owner.view.snapshot.return_value = Status(video="live", paused=True, audio="live")
        owner.view.input_detail.return_value = ""
        owner.control = Mock(mask=31)
        owner.set_busy(True)
        self.assertTrue(owner.languageButton.isEnabled())
        for index, pause, key in ((2, "恢复输入", "F10 停止"), (3, "Resume Input", "F10 Stop")):
            owner.languageButton.menu().performActionForItemAtIndex_(index)
            self.assertEqual(owner.pause.title(), pause)
            self.assertIn(key, owner.keys.stringValue())
            self.assertTrue(owner.overlay.state())
            self.assertIs(owner.preferences, CATALOG.defaults)
        owner.view.stop.assert_not_called()
        owner.control.send.assert_not_called()
        checks.assert_called_once()
