"""Exercise the actual hook dispatch and owner thread behind a fake DLL boundary."""

import ctypes
from queue import Empty, Queue
from threading import Event, Thread, current_thread
import unittest
from unittest.mock import patch

# Import is allowed even without a desktop, and must not load the desktop DLLs.
with patch.object(ctypes, "WinDLL", create=True, side_effect=AssertionError("device access")):
    from client.platform.windows import controls
    from client.platform.windows.controls._native import Win32, _Key, _Mouse


class FakeAPI:
    module = object()
    callback = staticmethod(lambda fn: fn)

    def __init__(self):
        self.handlers = {}
        self.pending = Queue()
        self.owner = None
        self.fail_install = None
        self.fail_remove = None
        self.removed = []
        self.held = frozenset()
        self.active = True
        self.probes = 0
        self.gate = Event()
        self.gate.set()
        self.entered = Event()

    def install(self, kind, handler, module, destination):
        self.owner = current_thread()
        self.entered.set()
        if not self.gate.wait(2):
            raise RuntimeError("test registration timeout")
        if kind == self.fail_install:
            return None
        self.handlers[kind] = handler
        return kind

    def remove(self, handle):
        if self.owner is not current_thread():
            raise AssertionError("unhook did not run on owner")
        self.removed.append(handle)
        del self.handlers[handle]
        return handle != self.fail_remove

    def key_state(self, key):
        self.probes += 1
        return -32768 if key in self.held else 0

    def active_desktop(self):
        return self.active

    def forward(self, *_):
        return 123

    def pump(self):
        try:
            invoke = self.pending.get(timeout=0.01)
        except Empty:
            return
        invoke()

    def send(self, hook, message, packet, code=0):
        result = Queue()

        def invoke():
            result.put(self.handlers[hook](code, message, ctypes.addressof(packet)))

        self.pending.put(invoke)
        return result.get(timeout=2)


class Lifecycle(unittest.TestCase):
    def setUp(self):
        guard = patch.object(ctypes, "WinDLL", create=True,
                             side_effect=AssertionError("No Windows calls allowed"))
        guard.start()
        self.addCleanup(guard.stop)
        self.api = FakeAPI()
        mock = patch.object(controls, "Win32", return_value=self.api)
        self.factory = mock.start()
        self.addCleanup(mock.stop)
        self.events = []

    def instance(self, callback=None, priority=True):
        control = controls.WindowsControls(callback or self.events.append, priority)
        self.addCleanup(control.close)
        return control

    def test_lazy_open_and_joinable_stop_without_reuse(self):
        control = self.instance()
        self.factory.assert_not_called()
        control.start()
        self.assertEqual(set(self.api.handlers), {13, 14})
        self.assertIsNot(self.api.owner, current_thread())
        with self.assertRaises(RuntimeError):
            control.start()
        control.stop()
        control.close()
        control.close()
        self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.api.removed, [14, 13])
        self.assertIsNone(control.failure)
        with self.assertRaises(RuntimeError):
            control.start()

    def test_abandoned_grant_never_opens(self):
        control = self.instance()
        control.stop()
        with self.assertRaises(RuntimeError):
            control.start()
        self.factory.assert_not_called()

    def test_registration_barrier_and_stop_during_start(self):
        self.api.gate.clear()
        control = self.instance()
        results = []

        def start():
            try:
                control.start()
                results.append("armed")
            except RuntimeError:
                results.append("refused")

        starter = Thread(target=start)
        starter.start()
        self.assertTrue(self.api.entered.wait(2))
        self.assertEqual(results, [])
        control.stop()
        self.api.gate.set()
        starter.join(2)
        self.assertEqual(results, ["refused"])
        self.assertFalse(self.api.handlers)
        self.assertEqual(self.api.removed, [13])
        self.assertEqual(self.api.probes, 0)

    def test_missing_hook_refuses_grant_and_cleans_partial_start(self):
        for fail in (13, 14):
            self.api.fail_install = fail
            control = self.instance()
            with self.assertRaisesRegex(RuntimeError, "initialize"):
                control.start()
            self.assertFalse(self.api.handlers)
            self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.api.removed, [13])
        self.assertEqual(self.events, [])

    def test_no_platform_rejects_start_without_callback_or_device(self):
        self.factory.side_effect = OSError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "initialize"):
            self.instance().start()
        self.assertEqual(self.api.probes, 0)
        self.assertEqual(self.events, [])

    def test_initial_protected_button_before_ready(self):
        self.api.held = {1}
        self.instance().start()
        self.assertEqual(self.events, ["manual"])

    def test_no_input_desktop_refuses_start_before_polling(self):
        self.api.active = False
        with self.assertRaisesRegex(RuntimeError, "initialize"):
            self.instance().start()
        self.assertEqual(self.api.probes, 0)
        self.assertEqual(self.api.removed, [14, 13])

    def test_native_desktop_info_failure_never_counts_as_readable(self):
        self.api._desktop = object()
        def mark(desktop, index, value, *_):
            self.assertIs(desktop, self.api._desktop)
            self.assertEqual(index, 6)
            value._obj.value = True
            return True
        self.api._info = mark
        self.assertTrue(Win32.active_desktop(self.api))
        self.api._info = lambda *_: False
        self.assertFalse(Win32.active_desktop(self.api))

    def test_held_emergency_key_refuses_start(self):
        self.api.held = {0x79}
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.instance().start()
        self.assertEqual(self.events, ["revoke"])
        self.assertFalse(self.api.handlers)

    def test_hook_dispatch_skips_injected_and_negative_codes(self):
        self.instance().start()
        self.assertEqual(self.api.send(13, 0x100, _Key(vk=0x77), -1), 123)
        self.assertEqual(self.api.send(13, 0x100, _Key(vk=0x79, flags=0x10)), 123)
        self.assertEqual(self.api.send(14, 0x200, _Mouse(flags=1)), 123)
        self.assertEqual(self.events, [])
        self.assertEqual(self.api.send(14, 0x20B, _Mouse(data=2 << 16)), 123)
        self.assertEqual(self.api.send(13, 0x100, _Key(vk=0x77)), 1)
        self.assertEqual(self.api.send(13, 0x100, _Key(vk=0x78)), 1)
        self.assertEqual(self.events, ["manual", "pause", "resume"])

    def test_stop_from_callback_is_nonblocking_and_terminal(self):
        def local(kind):
            self.events.append(kind)
            if kind == "revoke":
                control.stop()

        control = self.instance(local, priority=False)
        control.start()
        self.assertEqual(set(self.api.handlers), {13})
        self.assertEqual(self.api.send(13, 0x100, _Key(vk=0x79)), 1)
        self.api.owner.join(2)
        self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.events, ["revoke"])
        self.assertEqual(self.api.removed, [13])
        self.assertIsNone(control.failure)

    def test_revoke_is_terminal_without_application_stop(self):
        control = self.instance()
        control.start()
        self.api.send(13, 0x100, _Key(vk=0x79))
        self.api.owner.join(2)
        self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.events, ["revoke"])
        self.assertFalse(self.api.handlers)

    def test_application_can_request_stop_inside_nonterminal_callback(self):
        def pause_and_stop(kind):
            self.events.append(kind)
            control.stop()

        control = self.instance(pause_and_stop)
        control.start()
        self.api.send(13, 0x100, _Key(vk=0x77))
        self.api.owner.join(2)
        self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.events, ["pause"])
        self.assertFalse(self.api.handlers)

    def test_callback_failure_on_initial_hold_refuses_grant(self):
        self.api.held = {1}

        def rejected(kind):
            raise ValueError("application refused initial state")

        with self.assertRaisesRegex(RuntimeError, "initialize"):
            self.instance(rejected).start()
        self.assertFalse(self.api.handlers)

    def test_exception_in_control_callback_revokes_without_logging_input(self):
        def broken(kind):
            self.events.append(kind)
            if kind == "pause":
                raise ValueError("sensitive detail")

        control = self.instance(broken)
        control.start()
        self.api.send(13, 0x100, _Key(vk=0x77))
        self.api.owner.join(2)
        self.assertEqual(self.events, ["pause", "revoke"])
        self.assertNotIn("sensitive", control.failure)
        self.assertFalse(self.api.handlers)

    def test_pump_failure_is_terminal_and_revokes_once(self):
        def fail():
            raise OSError("pump unavailable")

        control = self.instance()
        control.start()
        self.api.pending.put(fail)
        self.api.owner.join(2)
        self.assertFalse(self.api.owner.is_alive())
        self.assertEqual(self.events, ["revoke"])
        self.assertIn("revoking", control.failure)
        self.assertFalse(self.api.handlers)

    def test_revocation_callback_failure_is_reported_without_retry(self):
        def rejected(kind):
            self.events.append(kind)
            raise ValueError("sensitive detail")

        control = self.instance(rejected)
        control.start()
        self.api.send(13, 0x100, _Key(vk=0x77))
        self.api.owner.join(2)
        self.assertEqual(self.events, ["pause", "revoke"])
        self.assertIn("revocation callback failed", control.failure)
        self.assertFalse(self.api.handlers)

    def test_f10_delivery_failure_is_not_silently_successful(self):
        def rejected(kind):
            self.events.append(kind)
            raise ValueError("sensitive detail")

        control = self.instance(rejected)
        control.start()
        self.api.send(13, 0x100, _Key(vk=0x79))
        self.api.owner.join(2)
        self.assertEqual(self.events, ["revoke"])
        self.assertIn("revocation callback failed", control.failure)
        self.assertNotIn("sensitive", control.failure)
        self.assertFalse(self.api.handlers)

    def test_cleanup_attempts_both_even_on_failure(self):
        self.api.fail_remove = 14
        control = self.instance()
        control.start()
        control.close()
        self.assertEqual(self.api.removed, [14, 13])
        self.assertIn("cleanup", control.failure)

    def test_native_wait_errors_and_unexpected_quit_fail_closed(self):
        self.api.wait = lambda *_: 0xFFFFFFFF
        with self.assertRaises(OSError):
            Win32.pump(self.api)

        def quit_message(msg, *_):
            msg._obj.message = 0x0012
            return True

        self.api.wait = lambda *_: 0
        self.api.peek = quit_message
        with self.assertRaises(OSError):
            Win32.pump(self.api)
