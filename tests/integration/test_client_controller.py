"""No GUI, native capture or network required to drive the complete start flow."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from client.app._session import Phase, SessionView
from client.app.approval import Pending, StartIntent
from client.app.controller import SessionController


class Controller(TestCase):
    def setUp(self):
        prefs = NS(hz=2.)
        self.settings = Mock(incompatible=None, pending=False, warm=False, selected=prefs,
                             catalog=NS(defaults=NS(model="QWEN"), input=True, audio=True, overlay=True))
        self.settings.unavailable.return_value = frozenset()
        self.settings.validate.return_value = NS(selected=prefs)
        self.owner = SessionController(Mock(), self.settings, persistent_marks=True)
        self.addCleanup(self.owner.close)
        self.intent = StartIntent.capture(self.settings, input=True, audio=True, overlay=True,
                                          microphone=True, display=True)
        self.launch = self.enterContext(patch.object(SessionView, "launch", autospec=True))
        self.hooks = dict(prepare=Mock(), attach=Mock(), show=Mock())

    def begin(self, *, checked=None, request=None):
        return self.owner.authorize(request or self.intent, "QWEN", checked=checked, **self.hooks)

    def test_optional_layer_fallback_keeps_audio_disabled(self):
        self.settings.warm = True
        self.hooks["attach"].side_effect = OSError("no overlay")
        request = replace(self.intent, audio=False)
        view = self.begin(request=request)
        self.assertFalse(view.grant.overlay or view.grant.audio)
        self.launch.assert_called_once()

    def test_recheck_is_one_shot_and_cannot_change_consent(self):
        self.assertIs(self.begin(), Pending.CHECK)
        self.settings.refresh.assert_called_once()
        ticket = self.owner.pending
        self.assertIs(self.begin(checked=replace(ticket)), Pending.BLOCKED)
        self.assertIs(self.begin(checked=ticket, request=replace(ticket, audio=False)), Pending.BLOCKED)
        self.assertIs(self.begin(checked=ticket), Pending.BLOCKED)
        self.launch.assert_not_called()

    def test_close_cancels_check_and_cannot_reopen(self):
        self.assertIs(self.begin(), Pending.CHECK)
        ticket = self.owner.pending
        self.owner.close()
        self.owner.close()
        self.settings.cancel_probe.assert_called_once()
        self.assertIs(self.begin(checked=ticket), Pending.BLOCKED)
        self.launch.assert_not_called()

    def test_optional_layer_failure_downgrades_only_display(self):
        self.assertIs(self.begin(), Pending.CHECK)
        self.hooks["attach"].side_effect = OSError("layer")
        view = self.begin(checked=self.owner.pending)
        original = self.hooks["prepare"].call_args.args[0]
        self.assertEqual(view.grant, replace(original.grant, overlay=False))
        self.assertTrue(original.snapshot().stopping)
        self.hooks["show"].assert_called_once_with(view, True)
        self.launch.assert_called_once_with(view, self.owner.start, loop=self.settings.loop)
        self.assertIs(self.begin(), Pending.BLOCKED)

    def test_mandatory_privacy_failure_or_close_never_starts(self):
        self.settings.warm = True
        self.hooks["prepare"].side_effect = OSError("privacy")
        with self.assertRaises(OSError):
            self.begin()
        self.assertIsNone(self.owner.active)
        self.hooks["prepare"].side_effect = lambda view: self.owner.close()
        with self.assertRaises(PermissionError):
            self.begin()
        self.hooks["attach"].assert_not_called()
        self.launch.assert_not_called()

    def test_fresh_click_renews_the_scope_and_rejects_early_retirement(self):
        self.settings.warm = True
        view = self.begin()
        self.settings.save.assert_not_called()
        self.assertIs(self.owner.active, view)
        with patch.object(view, "snapshot", return_value=NS(phase=Phase.RUNNING)):
            with self.assertRaises(RuntimeError):
                self.owner.retire(view)
        self.assertIs(self.begin(), Pending.BLOCKED)
        self.owner.retire(view)
        next_view = self.begin()
        self.assertGreater(next_view.grant.scope.epoch, view.grant.scope.epoch)
        self.assertIsNot(self.owner.active, view)
