"""Opt-in native Tk rendering with a temporary profile, no devices or session."""

import os
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from client.app.windows import _theme
from client.app.windows._panel import Panel
from client.app.windows._windows import Windows, _EXSTYLE, _FRAME, _STYLE
from client.app.preferences import ProfileSettings
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import EDITABLE, Preferences


@unittest.skipUnless(sys.platform == "win32" and os.getenv("SKYDIVELIGHT_TEST_WINDOW") == "1",
                     "requires opt-in Tk windows")
class Theme(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.temp = self.enterContext(TemporaryDirectory())
        self.start = Mock()

    def panel(self, language, dpi):
        self.root.tk.call("tk", "scaling", dpi / 72)
        settings = ProfileSettings(None, self.temp, language, deployment="DeepSeek",
                                   deployments={"DeepSeek": "DEEPSEEK", "Qwen4": "QWEN"})
        settings.load(DesktopCatalog(Preferences("DEEPSEEK", language, 2., True, "fixed", 128),
                              tuple(EDITABLE), 512, True, True, True, DesktopSupport(("windows",), ("short_js",)), thresholds=(393216, 131072)))
        return Panel(self.root, self.tk, self.ttk, None, self.start, "Synthetic", "Local test",
                     None, language, settings=settings, icons=_theme.install(self.root, self.tk, self.ttk))

    def test_speech_language_selector_does_not_change_ui_or_grant(self):
        panel = self.panel("zh", 96)
        panel._navigate("settings")
        self.root.update_idletasks()

        def children(parent):
            for child in parent.winfo_children():
                yield child
                yield from children(child)

        control, = (item for item in children(panel.body) if item.winfo_class() == "TCombobox"
                    and "跟随会话语言" in item.cget("values"))
        for index, expected in ((2, "en"), (1, "zh"), (0, None)):
            control.current(index)
            control.event_generate("<<ComboboxSelected>>")
            self.root.update()
            self.assertEqual(panel.settings.selected.asr_language, expected)
            self.assertEqual(panel.settings.language, "zh")
            self.start.assert_not_called()

    def test_zh_switch_rebuild_stays_in_same_group(self):
        panel = self.panel("zh", 96)
        self.assertEqual(panel.identity.cget("text"), "DeepSeek 已就绪")
        self.assertIn("语音暂不可用", panel.message.cget("text"))
        panel.settings.microphone = Mock()
        panel.settings.microphone.name = "Synthetic"
        panel._reload()
        self.root.update_idletasks()
        self.assertLessEqual(self.root.winfo_reqwidth(), 325)
        self.assertEqual(panel.brand.pack_slaves(), [panel.status])
        self.assertLessEqual(self.root.winfo_reqheight(), 116)
        self.assertEqual(panel.identity.cget("text"), "DeepSeek")
        self.assertEqual(panel.message.cget("text"), "尚未共享")
        self.assertGreaterEqual(panel.start_button.winfo_reqheight(), 46)
        self.assertIs(panel.status.pack_info()["in"], panel.brand)
        panel.settings.unsaved = True
        panel._availability()
        self.root.update_idletasks()
        self.assertIs(panel.status.pack_info()["in"], panel.footer)
        self.assertFalse(panel.app_name.cget("image"))
        self.assertIn("仅本次", panel.message.cget("text"))
        panel.settings.unsaved = False
        panel._availability()
        self.root.update_idletasks()
        self.assertLessEqual(self.root.winfo_reqheight(), 116)
        self.assertIs(panel.status.pack_info()["in"], panel.brand)
        panel.configure_button.invoke()
        panel.tabs.select(0)
        def toggle(name):
            return next(c for c in panel.choices if isinstance(c, self.ttk.Checkbutton)
                        and c.cget("text").startswith(name))
        self.assertNotIn("流式打字", [c.cget("text") for c in panel.choices
                                    if isinstance(c, self.ttk.Checkbutton)])
        toggle("游戏模式").invoke()
        self.assertEqual(panel.tabs.index("current"), 0)
        self.assertTrue(panel.settings.selected.stream_type)
        self.assertFalse(panel.settings.local.game_mode)
        toggle("游戏模式").invoke()
        self.assertTrue(panel.settings.local.game_mode)
        self.start.assert_not_called()

    def test_english_high_dpi_keeps_threshold_and_available_features(self):
        panel = self.panel("en", 144)
        self.root.update_idletasks()
        self.assertGreaterEqual(panel.start_button.winfo_reqheight(), 70)
        panel.configure_button.invoke()
        self.assertEqual([panel.tabs.tab(i, "text") for i in panel.tabs.tabs()],
                         ["General", "Observation"])
        self.assertIn("Default (384K)", [c.get() for c in panel.choices
                                         if isinstance(c, self.ttk.Combobox)])
        self.assertEqual(tuple(panel.destination["values"]), ("DeepSeek", "Qwen4"))
        self.assertEqual(panel._available_features(), dict(input=True, audio=False, overlay=False))
        panel._done()
        self.assertIn("Input", panel.access.cget("text"))
        self.assertIn("Synthetic", panel.access.cget("text"))
        self.assertIn("Local test", panel.access.cget("text"))
        self.assertEqual(panel.page, "home")
        with patch.object(panel.sessions, "authorize") as launch:
            panel.start_button.invoke()
            launch.assert_called_once()
            request = launch.call_args.args[0]
            self.assertTrue(request.input)
            self.assertFalse(request.audio or request.overlay)
        self.start.assert_not_called()

    def test_captionless_wrapper_keeps_taskbar_privacy_and_close(self):
        root, win = self.root, Windows()  # No single-instance event or connection.
        panel = self.panel("zh", 96)
        root.geometry("+5000+5000")
        win.custom_frame(root)
        root.deiconify()
        root.update()
        hwnd = win._root(root.winfo_id(), 2)
        self.assertFalse(root.overrideredirect())
        self.assertFalse(win._get(hwnd, _EXSTYLE) & 0x80)  # not WS_EX_TOOLWINDOW
        self.assertTrue(win._get(hwnd, _STYLE) & 0x20000)  # WS_MINIMIZEBOX
        self.assertGreaterEqual(root.winfo_width(), root.winfo_reqwidth())
        self.assertEqual(root.winfo_height(), root.winfo_reqheight())
        self.assertTrue(panel.start_button.winfo_ismapped())
        win.exclude(root)

        def buttons():
            header = panel.pages[panel.page].winfo_children()[0]
            return {child.cget("style"): child for child in header.winfo_children()
                    if isinstance(child, self.ttk.Button)}

        for page in ("home", "settings"):
            panel._navigate(page)
            root.update()
            self.assertIn("Close.Chrome.TButton", buttons())
            self.assertFalse(win._get(hwnd, _STYLE) & _FRAME)
            buttons()["Chrome.TButton"].invoke()
            root.update()
            self.assertTrue(win._iconic(hwnd))
            root.deiconify()
            root.update()
            self.assertEqual(win._root(root.winfo_id(), 2), hwnd)
            self.assertFalse(win._iconic(hwnd))
            self.assertFalse(win._get(hwnd, _STYLE) & _FRAME)
        view = panel.sessions.active = Mock()
        self.assertIs(panel.view, view)
        buttons()["Close.Chrome.TButton"].invoke()
        view.stop.assert_called_once_with()
        self.assertTrue(panel.closing)
        self.start.assert_not_called()

    def test_drag_only_on_our_window_background(self):
        root = self.root
        panel = self.panel("en", 144)
        root.geometry("+5000+5000")
        Windows().custom_frame(root)
        root.deiconify()
        root.update()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        # Only Tk events on our synthetic window, no SendInput or physical mouse.
        header = panel.pages["home"].winfo_children()[0]
        header.event_generate("<ButtonPress-1>", x=15, y=15)
        header.event_generate("<B1-Motion>", x=40, y=35)
        header.event_generate("<ButtonRelease-1>", x=40, y=35)
        root.update()
        self.assertEqual((root.winfo_rootx(), root.winfo_rooty()), (x+25, y+20))
        width, height = root.winfo_width(), root.winfo_height()
        root.event_generate("<ButtonPress-1>", x=width-1, y=height-1)
        root.event_generate("<B1-Motion>", x=width+29, y=height+29)
        root.event_generate("<ButtonRelease-1>", x=width+29, y=height+29)
        root.update()
        self.assertEqual((root.winfo_width(), root.winfo_height()), (width+30, height+30))
        self.start.assert_not_called()
