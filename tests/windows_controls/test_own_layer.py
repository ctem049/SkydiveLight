"""Opt-in, self-owned Windows fixture only. No hooks, audio or OS input."""
import os
import sys
import unittest

from client.app._display import Picture
from tests.windows_capture.test_window import Pattern


@unittest.skipUnless(sys.platform == "win32" and os.getenv("SKYDIVELIGHT_TEST_WINDOW") == "1",
                     "requires opt-in self-owned window")
class Layer(unittest.TestCase):
    def test_exclusion_click_through_flags_and_drawing(self):
        import tkinter as tk
        from client.app.windows._canvas import CanvasLayer, paint
        from client.app.windows._windows import Windows, _PASSIVE, _EXSTYLE
        from client.platform.windows.capture import Window
        from client.platform.windows.capture.geometry import physical_pixels

        pattern = Pattern()
        pattern.thread.start()
        self.addCleanup(pattern.thread.join, 3)
        self.addCleanup(pattern.close.set)
        hwnd = pattern.startup.get(timeout=4)
        if isinstance(hwnd, BaseException):
            raise hwnd
        self.enterContext(physical_pixels())
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        windows = Windows()  # Do not register or signal the real app's single-instance event.
        layer = CanvasLayer(tk, root, windows, Window(hwnd))
        self.addCleanup(layer.close)
        top = windows._root(layer.window.winfo_id(), 2)
        self.assertEqual(windows._get(top, _EXSTYLE) & _PASSIVE, _PASSIVE)
        # The test fixture does not take foreground. Exercise paint directly.
        from dataclasses import replace
        from .test_display import BASIS, GRANT, event, mark, say
        from client.app._display import Display
        now = 0.
        display = Display(GRANT, persistent_marks=True, clock=lambda: now)
        width, height = layer.area.size
        basis = replace(BASIS, frame=replace(BASIS.frame, width=width, height=height))
        display.post(mark(1, basis=basis, persistent=True, shape="box", points=[[10, 10], [100, 50]]))
        now = 29.999
        display.post(event(source="content", text="hidden"))
        for uid in range(1, 7):
            display.post(say("Test · 测试 " + str(uid), "commit", uid))
        picture = layer.read(display)
        self.assertIn("测试 6", picture.captions[0])
        self.assertNotIn("hidden", picture.captions[0])
        self.assertNotIn("测试 3", picture.captions[0])
        self.assertEqual(paint(layer.canvas, layer.area, picture), (1,))
        text, = (tag for tag in layer.canvas.find_withtag("caption")
                 if layer.canvas.type(tag) == "text")
        self.assertEqual(layer.canvas.itemcget(text, "text"), picture.captions[0])
        x, y, r, b = layer.canvas.bbox(text)
        self.assertTrue(0 <= x < r <= layer.area.size[0] and 0 <= y < b <= layer.area.size[1])
        root.update_idletasks()
        self.assertTrue(any(layer.canvas.type(tag) == "text" for tag in layer.canvas.find_all()))
        self.assertTrue(any(layer.canvas.type(tag) == "rectangle" for tag in layer.canvas.find_all()))
        now = 30.
        self.assertEqual(paint(layer.canvas, layer.area, layer.read(display)), ())
        self.assertFalse(layer.canvas.find_withtag("mark"))
        self.assertTrue(layer.canvas.find_withtag("caption"))
        paint(layer.canvas, layer.area, Picture())
        self.assertFalse(layer.canvas.find_all())
