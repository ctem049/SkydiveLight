"""Synthetic permission windows and session callbacks. No Tk or device initialization."""

import asyncio
import ctypes
from dataclasses import replace
from threading import Event, Thread, current_thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from client.app import SessionView, run_panel
from client.app.windows._panel import Panel, _summary
from client.app.windows._windows import Windows
from shared.events import Grant, Scope, SpeechAck


GRANT = Grant(Scope("panel", 1), True, True, True, False)


def finished(view):
    deadline = monotonic() + 3
    while not view.snapshot().done:
        if monotonic() >= deadline:
            raise AssertionError("session did not shut down")
        sleep(.001)
    return view.snapshot()


class SessionTests(unittest.TestCase):
    def test_stop_before_worker_scheduled_does_not_enter_device_callback(self):
        from client.app._session import Phase
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)
        view = SessionView(GRANT)
        start = Mock()
        self.assertIs(view.snapshot().phase, Phase.READY)
        view.launch(start, loop=loop)
        self.assertIs(view.snapshot().phase, Phase.STARTING)
        view.stop()
        view.stop()
        view.bind_annotations(Mock())
        self.assertIsNone(view._report_marks)
        self.assertTrue(view.snapshot().stopping)
        loop.run_until_complete(asyncio.sleep(0))
        self.assertTrue(view.snapshot().done)
        start.assert_not_called()
        with self.assertRaises(RuntimeError):
            view.launch(start, loop=loop)

    def test_closed_worker_loop_is_terminal_and_cannot_rebind(self):
        loop = asyncio.new_event_loop()
        loop.close()
        view = SessionView(GRANT)
        with self.assertRaises(RuntimeError):
            view.launch(Mock(), loop=loop)
        self.assertEqual(view.snapshot().error, "ThreadError")
        self.assertTrue(view.snapshot().done)
        view.bind_annotations(Mock())
        self.assertIsNone(view._report_marks)
        with self.assertRaises(RuntimeError):
            view.bind(Mock())

    def test_broken_stop_is_not_retried_and_cancels_worker_for_cleanup(self):
        bound, cleaned = Event(), Event()
        local = Mock(side_effect=OSError("sensitive device detail"))
        view = SessionView(GRANT)

        async def start(grant, ui):
            ui.bind(local)
            bound.set()
            try:
                await asyncio.sleep(2)
            finally:
                cleaned.set()

        view.launch(start)
        self.assertTrue(bound.wait(2))
        view.stop()
        self.assertTrue(cleaned.wait(1))
        self.assertEqual(finished(view).error, "RevokeError")
        local.assert_called_once_with("revoke")

    def test_stop_during_startup_before_local_binding_is_latched_once(self):
        waiting, proceed = Event(), Event()
        events = []
        owner = current_thread()
        view = SessionView(GRANT)

        async def start(grant, ui):
            self.assertIsNot(owner, current_thread())
            self.assertIs(grant, GRANT)
            waiting.set()
            self.assertTrue(proceed.wait(2))
            ui.bind(events.append)

        view.launch(start)
        self.assertTrue(waiting.wait(2))
        view.stop()
        view.stop()
        proceed.set()
        self.assertFalse(finished(view).error)
        self.assertEqual(events, ["revoke"])
        with self.assertRaises(RuntimeError):
            view.launch(start)
        with self.assertRaises(RuntimeError):
            view.bind(events.append)

    def test_slow_render_never_owns_status_lock_or_delays_local_stop(self):
        view = SessionView(GRANT)
        rendered, unblock, revoked = Event(), Event(), Event()
        read = []

        def slow_render():
            read.append(view.snapshot())
            rendered.set()
            unblock.wait(3)

        def local(kind):
            read.append(view.snapshot())  # callback can re-enter
            if kind == "revoke":
                revoked.set()

        view.bind(local)
        with self.assertRaises(RuntimeError):
            view.bind(local)
        main = Thread(target=slow_render)
        main.start()
        try:
            self.assertTrue(rendered.wait(2))
            for i in range(1000):
                view.update(video="live", received=i, observed=i // 10)
            view.update(audio="live", paused=True, manual=True)
            view.stop()
            self.assertTrue(revoked.is_set())
            self.assertTrue(main.is_alive())
            self.assertEqual((read[0].received, read[1].received, read[1].observed), (None, 999, 99))
            self.assertTrue(read[1].paused and read[1].manual and read[1].stopping)
        finally:
            unblock.set()
            main.join(2)

    def test_exit_clears_sensitive_preview_but_preserves_confirmed_receipts_until_closed(self):
        for exit_kind in ("local", "remote"):
            with self.subTest(exit_kind=exit_kind):
                view = SessionView(replace(GRANT, overlay=True))
                report = Mock()
                view.bind_annotations(report)
                ack = SpeechAck(GRANT.scope, "first", 1, "req", 1, 2, False)
                view.speech_ack(ack)
                view.update(audio="live", voice_notice="final", speech_tail="sample", level=60)
                self.assertEqual(view.snapshot().speech_tail, "sample")
                if exit_kind == "local":
                    view.stop()
                else:
                    view.update(end_reason="remote")
                view.update(audio="live", voice_notice="final", speech_tail="late", level=40, completed=2)
                view.speech_ack(replace(ack, speech_revision=2))
                view.bind_annotations(report)
                view.annotations((1,))
                report.assert_not_called()
                status = view.snapshot()
                self.assertEqual((status.speech_tail, status.voice_notice, status.level), ("", "", None))
                self.assertEqual((status.completed, status.speech_ack[0].event), (2, ack))
                view._finish("")
                self.assertFalse(view.snapshot().speech_ack)

    def test_foreign_ack_failure_and_late_status_are_isolated(self):
        view = SessionView(GRANT)
        ack = SpeechAck(GRANT.scope, "a", 1, "request", 1, 2, False)
        view.speech_ack(replace(ack, scope=Scope("panel", 2)))
        self.assertFalse(view.snapshot().speech_ack)
        view.speech_ack(ack)
        self.assertTrue(view.snapshot().speech_ack)

        async def fail(grant, ui):
            raise OSError("do not display this endpoint")

        view.launch(fail)
        final = finished(view)
        view.update(video="live", audio="live")
        self.assertIs(view.snapshot(), final)
        self.assertEqual((final.error, final.video, final.audio), ("OSError", "off", "off"))
        self.assertNotIn("endpoint", str(final))
        self.assertFalse(SessionView(replace(GRANT, audio=False)).snapshot().speech_ack)

    def test_adoption_average_is_separate_from_target_and_audio(self):
        view = SessionView(GRANT)
        view.update(observed=20, received=200, hz=2, input_issue="unknown", paused=True,
                    voice_notice="saved", speech_tail="new instruction")
        text = _summary(False, GRANT, view.snapshot(), 20.)[1]
        for value in ("Avg 1.00 Hz", "Target 2 Hz", "Adopted 20", "unknown", "new instruction"):
            self.assertIn(value, text)
        view.update(voice_notice="", input_issue="not_sent")
        text = _summary(True, GRANT, view.snapshot(), 20.)[1]
        self.assertIn("动作未发出", text)
        self.assertNotIn("new instruction", text)

    def test_bilingual_facts_are_independent_even_when_paused(self):
        view = SessionView(GRANT)
        view.update(video="live", audio="live", paused=True, manual=True, received=12)
        for zh, values in [(True, ("共享", "录音中", "暂停", "手动")), (False,
                           ("Sharing", "recording", "Paused", "Manual"))]:
            facts, stats = _summary(zh, GRANT, view.snapshot(), 73)
            for value in values:
                self.assertIn(value, facts)
            self.assertIn("01:13", stats)
            self.assertIn("12", stats)
            self.assertNotIn("Adopted", stats)
            self.assertNotIn("模型采用", stats)
        view.update(audio="private device error", observed=3)
        facts, stats = _summary(False, GRANT, view.snapshot(), 90)
        self.assertIn("Audio error", facts)
        self.assertIn("Adopted 3", stats)
        self.assertNotIn("private", facts)


class Variable:
    def __init__(self, root, value):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ctypes, "WinDLL", create=True, side_effect=AssertionError))
        self.root, self.tk, self.windows = Mock(), Mock(), Mock()
        self.tk.BooleanVar = Variable
        overlay = self.tk.Toplevel.return_value
        overlay.winfo_screenwidth.return_value = 1024
        overlay.winfo_reqwidth.return_value = 300
        self.windows.wake_requested.return_value = False
        self.grants = []

    def panel(self, start, mic="Synthetic mic"):
        return Panel(self.root, self.tk, Mock(), self.windows, start,
                     "Test window", "Test service", mic, "en")

    def test_explicit_click_scope_renewal_no_auto_reconnect_and_repeated_stop(self):
        bound, stopped = Event(), Event()
        events = []

        def local(kind):
            events.append(kind)
            stopped.set()

        async def start(grant, view):
            self.grants.append(grant)
            view.bind(local)
            bound.set()
            self.assertTrue(stopped.wait(2))

        panel = self.panel(start)
        self.windows.wake_requested.return_value = True
        panel.tick()
        self.root.lift.assert_called_once()
        self.windows.wake_requested.return_value = False
        self.root.deiconify.reset_mock()
        self.assertFalse(self.grants)
        panel.authorize()
        self.assertTrue(bound.wait(2))
        self.root.iconify.assert_called_once()
        self.root.withdraw.assert_not_called()
        panel.authorize()
        panel.tick()
        self.root.deiconify.assert_not_called()
        self.assertEqual(len(self.grants), 1)
        first = self.grants[0]
        self.assertEqual(first, replace(GRANT, scope=first.scope))
        panel.stop()
        panel.stop()
        self.assertFalse(finished(panel.view).error)
        panel.tick()
        self.assertIsNone(panel.view)
        self.root.deiconify.assert_called_once()
        self.assertTrue(panel._available_features()["input"] and panel._available_features()["audio"])
        panel.microphone = None
        self.assertEqual(events, ["revoke"])
        bound.clear()
        stopped.clear()
        panel.authorize()
        self.assertTrue(bound.wait(2))
        panel.close()
        self.assertFalse(finished(panel.view).error)
        panel.tick()
        self.root.quit.assert_called_once()
        second = self.grants[1]
        self.assertEqual(second, replace(first, scope=second.scope, audio=False))
        self.assertNotEqual(first.scope.session_id, second.scope.session_id)
        self.assertGreater(second.scope.epoch, first.scope.epoch)
        self.assertEqual(events, ["revoke", "revoke"])

    def test_affinity_failure_before_session_blocks_start_and_keeps_settings(self):
        self.windows.exclude.side_effect = [None, OSError("unsupported")]
        start = Mock()
        panel = self.panel(start)
        panel.authorize()
        self.windows.exclude.assert_called_with(panel.overlay, passive=True)
        start.assert_not_called()
        self.assertIsNone(panel.view)
        self.assertTrue(panel._available_features()["audio"])
        panel.overlay.withdraw.assert_called()
        self.assertIn("Start failed", panel.message.configure.call_args.kwargs["text"])

    def test_unconfigured_mic_cannot_be_granted(self):
        async def start(grant, ui):
            self.grants.append(grant)
        panel = self.panel(start, mic=None)
        panel.authorize()
        self.assertFalse(finished(panel.view).error)
        self.assertFalse(self.grants[0].audio)

    def test_reject_ambiguous_labels_and_off_main_thread_before_opening_gui(self):
        with self.assertRaises(ValueError):
            run_panel(Mock(), target_name="", peer_name="peer")
        with patch("client.app.windows._panel.current_thread", return_value=object()):
            with self.assertRaises(RuntimeError):
                run_panel(Mock(), target_name="target", peer_name="peer")


class NativeWindowTests(unittest.TestCase):
    def test_duplicate_only_signals_existing_instance(self):
        windows = object.__new__(Windows)
        windows._create = Mock(return_value=13)
        windows._signal = Mock(return_value=True)
        windows._close = Mock()
        with patch.object(ctypes, "set_last_error", create=True), patch.object(
                ctypes, "get_last_error", return_value=183, create=True):
            with windows as owner:
                self.assertIsNone(owner)
        windows._signal.assert_called_once_with(13)
        windows._close.assert_called_once_with(13)

    def test_clickthrough_and_capture_exclusion_must_read_back_on_toplevel(self):
        window = object.__new__(Windows)
        widget = Mock()
        widget.winfo_id.return_value = 101
        window._root = Mock(return_value=222)
        window._get = Mock(side_effect=[8, 0x8080028, 8, 8])
        window._set = Mock()
        window._protect = Mock(return_value=True)
        window._read = lambda hwnd, out: setattr(out._obj, "value", 0x11) or True
        window.exclude(widget, passive=True)
        window._root.assert_called_once_with(101, 2)
        window._set.assert_called_once_with(222, -20, 0x8080028)
        window._protect.assert_called_once_with(222, 0x11)
        with self.assertRaises(OSError):
            window.exclude(widget, passive=True)
        window._read = lambda hwnd, out: True
        with self.assertRaises(OSError):
            window.exclude(widget)
