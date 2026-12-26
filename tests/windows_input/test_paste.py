"""Local synthetic handles and keyboard packets only. No clipboard OS calls."""

import asyncio
import ctypes as C
import json
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import patch

from client.input import InputExecutor, InputOptions, Refused, Uncertain
from client.platform.windows.input import WindowsDevice
from client.platform.windows.input.clipboard import (
    MAX_FORMAT, Clipboard, LOCALE, OEMTEXT, TEXT, UNICODETEXT,
)
from client.platform.windows.input.packets import KEY_UP, TAG, VK
from client.platform.windows.input.paste import attempt, method
from shared.events import Action, Basis, Control
from tests.server.fakes import frame_clock, GRANT, SCOPE, frame
from .test_windows import API


SNAPSHOT = {UNICODETEXT: "模拟😀\0".encode("utf-16-le"), TEXT: b"alpha\0\0",
            OEMTEXT: b"beta\0", LOCALE: b"\x04\x08\0\0"}


class LocalClipboard(Clipboard):
    """Exercises the real stage, raw copy, rollback, restore and free logic."""

    def __init__(self, initial=None):
        self.storage = {}
        self.content = {}
        self.saved = []
        self.pending = {}
        self.window = 42
        self.writer = 11
        self.seq = 1
        self.reads = []
        self.clears = 0
        self.freed = 0
        self.fail = False
        self.opened = False
        self.on_publish = None
        self.load(initial or {})

    def load(self, formats):
        self.content = {k: self.buffer(v) for k, v in formats.items()}

    def buffer(self, data):
        memory = C.create_string_buffer(data, len(data))
        handle = C.addressof(memory)
        self.storage[handle] = memory
        return handle

    def result(self):
        return {k: self.storage[h].raw for k, h in self.content.items()}

    def create(self, *args):
        return 42

    def destroy(self, hwnd):
        pass

    def owner(self):
        return self.writer

    def sequence(self):
        return self.seq

    def open(self, hwnd):
        assert not self.opened
        self.opened = True
        return 1

    def close(self):
        assert self.opened
        self.opened = False

    def empty(self):
        assert self.opened
        self.clears += 1
        self.content = {}
        self.writer = self.window
        self.seq += 1
        return 1

    def _next(self, code):
        ordered = list(self.content)
        idx = ordered.index(code) + 1 if code else 0
        return ordered[idx] if idx < len(ordered) else 0

    def read(self, code):
        self.reads.append(code)
        return self.content[code]

    def write(self, code, memory):
        assert self.opened
        if self.fail and code == UNICODETEXT:
            self.fail = False
            return 0
        self.seq += 1
        self.content[code] = memory
        return memory

    def register(self, name):
        return {"ExcludeClipboardContentFromMonitorProcessing": 100,
                "CanIncludeInClipboardHistory": 101,
                "CanUploadToCloudClipboard": 102}[name]

    def allocate(self, flags, size):
        return self.buffer(bytes(size))

    def lock(self, handle):
        return handle

    def unlock(self, handle):
        pass

    def free(self, handle):
        assert not any(self.storage.pop(handle).raw)
        self.freed += 1

    def size(self, handle):
        return len(self.storage[handle].raw)

    def deliver(self):
        if self.on_publish:
            self.on_publish()


class ClipboardTests(TestCase):
    def test_round_trip_all_supported_formats_empty_and_unicode(self):
        for initial in ({}, SNAPSHOT, {UNICODETEXT: b"\0\0"}):
            with self.subTest(formats=list(initial)), LocalClipboard(initial) as board:
                def staged():
                    self.assertEqual(board.result(), {100: bytes(4), 101: bytes(4),
                                                      102: bytes(4), 13: b"a\0\0\0"})

                board.on_publish = staged
                self.assertTrue(attempt(board, "a", lambda: None))
                self.assertEqual(board.result(), initial)
                self.assertEqual(board.clears, 2)
                self.assertFalse(board.pending)

    def test_disallowed_sets_never_read_or_replace(self):
        for initial in ({TEXT: b"abc"}, {LOCALE: bytes(4)},
                        {**SNAPSHOT, 0xC123: b"rtf"}, {**SNAPSHOT, 2: b"bitmap"}):
            with LocalClipboard(initial) as board:
                self.assertFalse(attempt(board, "a", lambda: None))
                self.assertFalse(board.reads)
                self.assertFalse(board.clears)
                self.assertEqual(board.result(), initial)

    def test_four_mib_per_format_before_destructive_change(self):
        for size in (MAX_FORMAT, MAX_FORMAT + 1):
            with LocalClipboard(SNAPSHOT) as board:
                # Limit reported by the simulated HGLOBAL of a single format.
                board.size = lambda handle: size if handle == board.content[TEXT] else 4
                if size == MAX_FORMAT:
                    # Use real, private synthetic buffers for this permitted copy.
                    board.load({TEXT: bytes(size), UNICODETEXT: bytes(4)})
                    self.assertTrue(attempt(board, "x", lambda: None))
                    self.assertEqual(len(board.result()[TEXT]), size)
                else:
                    self.assertFalse(attempt(board, "x", lambda: None))
                    self.assertFalse(board.clears)
                    self.assertEqual(board.result(), SNAPSHOT)

    def test_concurrent_change_of_either_owner_or_version_blocks_restore(self):
        for attr in ("writer", "seq"):
            with LocalClipboard(SNAPSHOT) as board:
                def other_copy():
                    setattr(board, attr, 999)
                    board.load({UNICODETEXT: b"n\0\0\0"})

                board.on_publish = other_copy
                with self.assertRaises(Uncertain):
                    attempt(board, "x", lambda: None)
                self.assertEqual(board.clears, 1)
                self.assertEqual(board.result(), {UNICODETEXT: b"n\0\0\0"})
            self.assertEqual(board.freed, len(SNAPSHOT))

    def test_lost_authority_after_snapshot_never_replaces_original(self):
        def refuse():
            raise Refused

        with LocalClipboard(SNAPSHOT) as board:
            board.before_replace = refuse
            with self.assertRaises(Refused):
                attempt(board, "x", lambda: None)
            self.assertFalse(board.clears)
            self.assertEqual(board.result(), SNAPSHOT)
        self.assertEqual(board.freed, len(SNAPSHOT) + 4)

    def test_stage_failure_rolls_back_before_unlock(self):
        with LocalClipboard(SNAPSHOT) as board:
            board.fail = True
            with self.assertRaises(Uncertain):
                attempt(board, "x", lambda: None)
            self.assertEqual(board.result(), SNAPSHOT)
            self.assertFalse(board.opened)
        self.assertEqual(board.freed, 1)


class Browser(API):
    def __init__(self, target="Chrome_RenderWidgetHostHWND"):
        super().__init__()
        self.screen_rects = ((0, 0, 512, 768),)
        self.name = target
        self.board = LocalClipboard(SNAPSHOT)
        self.pastes = []
        self.before_send = None

    def clipboard(self):
        return self.board

    def class_name(self, focus):
        return self.name

    def paste_message(self, focus, *, permit):
        permit()
        self.pastes.append(focus)

    def scan(self, vk):
        if self.before_send:
            self.before_send()
        return 0x1D if vk == VK["Control_L"] else 0x2F


class ShortcutTests(TestCase):
    def setUp(self):
        self.api = Browser()
        self.device = WindowsDevice(api=self.api)
        self.device.bind_submit(lambda: None)
        self.guard()

    def guard(self):
        self.device.check(self.api.screens(), "type")

    def test_supported_browser_and_editor_routes_and_dangerous_target_fallback(self):
        for name in ("Chrome_WidgetWin_1", "MozillaWindowClass", "Chrome_RenderWidgetHostHWND",
                     "Internet Explorer_Server", "Scintilla"):
            self.assertEqual(method(name), "shortcut")
        for name in ("Edit", "RichEdit20W", "RICHEDIT50W"):
            self.assertEqual(method(name), "message")
        for name in ("", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS",
                     "Chrome_WidgetWin_broken", "Progman", "unknown"):
            self.api.name = name
            self.assertFalse(self.device.paste("a", self.guard))
        self.assertFalse(self.api.sent)
        self.assertFalse(self.api.board.reads)

    def test_ctrl_v_single_batch_matched_edges_and_restore(self):
        with patch("client.platform.windows.input.paste.sleep") as pause:
            self.assertTrue(self.device.paste("x", self.guard))
        pause.assert_called_once_with(.075)
        packets, = self.api.sent
        self.assertEqual([(p.key.vk, p.key.flags, p.key.extra) for p in packets],
                         [(162, 0, TAG), (86, 0, TAG), (86, KEY_UP, TAG), (162, KEY_UP, TAG)])
        self.assertEqual(self.api.board.result(), SNAPSHOT)

    def test_edit_keeps_targeted_message_and_no_keyboard(self):
        self.api.name = "Edit"
        self.assertTrue(self.device.paste("x", self.guard))
        self.assertEqual(self.api.pastes, [13])
        self.assertFalse(self.api.sent)
        self.assertEqual(self.api.board.result(), SNAPSHOT)

    def test_partial_insertion_releases_only_our_downs(self):
        for count, required in ((1, [162]), (2, [86, 162]), (3, [162])):
            api = Browser()
            d = WindowsDevice(api=api)
            d.bind_submit(lambda: None)
            d.check(api.screens(), "type")
            api.counts = [count]
            with self.assertRaises(Uncertain):
                d.paste("x", lambda: d.check(api.screens(), "type"))
            self.assertEqual(len(api.sent), 2)
            self.assertEqual([p.key.vk for p in api.sent[1]], required)
            self.assertTrue(all(p.key.flags & KEY_UP for p in api.sent[1]))
            self.assertEqual(api.board.result(), SNAPSHOT)

    def test_lost_focus_before_injection_restores_without_shortcut(self):
        self.api.before_send = lambda: setattr(self.api, "current", (10, 11, 12, 10, None))
        with self.assertRaises(Refused):
            self.device.paste("x", self.guard)
        self.assertFalse(self.api.sent)
        self.assertEqual(self.api.board.result(), SNAPSHOT)

    def test_change_during_key_preparation_never_pastes_new_copy(self):
        def copy():
            self.api.board.seq += 1
            self.api.board.load({UNICODETEXT: bytes(2)})

        self.api.before_send = copy
        with self.assertRaises(Uncertain):
            self.device.paste("x", self.guard)
        self.assertFalse(self.api.sent)
        self.assertEqual(self.api.board.result(), {UNICODETEXT: bytes(2)})


class ExecutorPaste(IsolatedAsyncioTestCase):
    async def deliver(self, api, *, enabled=True, allowed=True, takeover=False):
        options = InputOptions(type_paste=enabled, paste_threshold=1)
        ex = InputExecutor(GRANT, WindowsDevice(api=api), clock=frame_clock(), options=options, manual_priority=True)
        self.addAsyncCleanup(ex.aclose)
        if takeover:
            api.before_send = lambda: ex.stop(Control(SCOPE, 0, "manual", 12))
        ex.bind(frame(10), api.screens())
        args = {"text": "字", "allow_paste": allowed}
        action = Action("op/1", 0, Basis("R", 0, frame(10)), "type", json.dumps(args))
        ex.submit(action)
        ex.submit(action)
        result = await asyncio.wait_for(anext(ex.receipts()), 2)
        await ex.aclose()
        return result, ex

    async def test_handoff_during_shortcut_preparation_no_input(self):
        api = Browser()
        result, ex = await self.deliver(api, takeover=True)
        self.assertEqual(result.status, "cancelled")
        self.assertFalse(api.sent)
        self.assertEqual(api.board.result(), SNAPSHOT)
        self.assertFalse(ex.cleanup_failed)

    async def test_uncertain_release_is_terminal_and_never_replayed(self):
        api = Browser()
        api.counts = [2, 0]
        result, ex = await self.deliver(api)
        self.assertEqual(result.status, "unknown")
        self.assertTrue(ex.cleanup_failed)
        self.assertEqual(len(api.sent), 2)
        self.assertEqual(api.board.result(), SNAPSHOT)

    async def test_rich_clipboard_falls_back_to_unicode_without_reading(self):
        api = Browser()
        api.board = LocalClipboard({**SNAPSHOT, 0xC123: b"rtf"})
        result, _ = await self.deliver(api)
        self.assertEqual(result.status, "completed")
        self.assertFalse(api.board.reads)
        self.assertFalse(api.board.clears)
        self.assertEqual(api.sent[0][0].key.vk, 0)

    async def test_disabled_or_risky_shortcuts_do_not_touch_clipboard(self):
        for enabled, allowed, name in ((False, True, "Edit"), (True, False, "Edit"),
                                       (True, True, "ConsoleWindowClass")):
            api = Browser(name)
            result, _ = await self.deliver(api, enabled=enabled, allowed=allowed)
            self.assertEqual(result.status, "not_sent" if not enabled else "completed")
            self.assertFalse(api.board.reads)
            self.assertFalse(api.board.clears)
            self.assertEqual(len(api.sent), int(enabled))
            if api.sent:
                self.assertEqual(api.sent[0][0].key.vk, 0)
