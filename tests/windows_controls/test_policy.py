import unittest

from client.platform.windows.controls._policy import CHECK_MS, Policy, QUIET_NS


DOWN, UP, SYS_DOWN, SYS_UP = 0x100, 0x101, 0x104, 0x105
F8, F9, F10 = 0x77, 0x78, 0x79
CTRL, ALT = 0xA2, 0xA5


class LocalPolicy(unittest.TestCase):
    def setUp(self):
        self.new_grant()

    def new_grant(self):
        self.events = []
        self.now = 0
        self.policy = Policy(self.events.append, True, lambda: self.now)

    def wait(self, ns=QUIET_NS):
        self.now += ns
        self.policy.check()

    def test_chord_repeats_only_once_until_physical_release(self):
        p = self.policy
        self.assertFalse(p.keyboard(DOWN, CTRL, 0))
        self.assertFalse(p.keyboard(SYS_DOWN, ALT, 0))
        self.assertTrue(p.keyboard(SYS_DOWN, F8, 0x20))
        self.assertFalse(p.keyboard(UP, F8, 0x10))
        self.assertTrue(p.keyboard(SYS_DOWN, F8, 0x20))
        self.assertTrue(p.keyboard(SYS_UP, F8, 0x80))
        p.keyboard(SYS_UP, ALT, 0)
        p.keyboard(DOWN, F8, 0)
        p.keyboard(UP, F8, 0)
        self.wait()
        self.assertEqual(self.events, ["manual", "toggle_audio", "pause"])
        p.keyboard(UP, CTRL, 0)
        self.wait()
        self.assertEqual(self.events[-1], "handoff")
        self.assertTrue(p.keyboard(DOWN, F9, 0))
        self.assertTrue(p.keyboard(DOWN, F9, 0))
        self.assertTrue(p.keyboard(DOWN, F10, 0))
        self.assertEqual(self.events[-2:], ["resume", "revoke"])

    def test_manual_priority_off_keeps_shortcuts_and_filters_injection(self):
        p = Policy(self.events.append, False)
        p.prime(lambda k: k in {CTRL, ALT, 1})
        p.mouse(0x201, 0)
        p.keyboard(DOWN, 70, 0)
        p.keyboard(DOWN, F8, 0)
        p.keyboard(UP, F8, 0)
        p.keyboard(UP, CTRL, 0)
        p.keyboard(UP, ALT, 0)
        p.keyboard(DOWN, F8, 0)
        p.keyboard(DOWN, F9, 0)
        p.keyboard(DOWN, F10, 0x10)
        p.keyboard(DOWN, F10, 0)
        self.assertEqual(self.events, ["toggle_audio", "pause", "resume", "revoke"])

    def test_no_fresh_consent_from_held_shortcuts(self):
        p = self.policy
        p.prime(lambda k: k in {CTRL, ALT, F8, F9})
        p.keyboard(SYS_DOWN, F8, 0)
        p.keyboard(DOWN, F9, 0)
        self.assertEqual(self.events, ["pause", "manual"])
        p.keyboard(UP, F9, 0)
        p.keyboard(DOWN, F9, 0)
        self.assertEqual(self.events[-1], "resume")

    def test_typematic_multiple_holds_and_last_release_clock(self):
        self.assertEqual((QUIET_NS, CHECK_MS), (1_000_000_000, 100))
        p = self.policy
        p.keyboard(DOWN, 70, 0)
        p.keyboard(DOWN, 70, 0)
        p.keyboard(DOWN, 71, 0)
        p.keyboard(UP, 71, 0)
        p.keyboard(UP, 70, 0x10)
        self.wait(10 * QUIET_NS)
        p.keyboard(UP, 70, 0)
        self.wait(QUIET_NS - 1)
        self.assertEqual(self.events, ["manual"])
        self.wait(1)
        self.wait()
        self.assertEqual(self.events, ["manual", "handoff"])

    def test_ordinary_startup_residue_is_not_a_new_user_hold(self):
        probes = []
        def initial(key):
            probes.append(key)
            return key == 70

        self.policy.prime(initial)
        self.assertEqual(probes.count(70), 1)
        self.wait(QUIET_NS - 1)
        self.assertEqual(self.events, ["manual"])
        self.now += 1
        self.policy.check(lambda _: self.fail("No new holds to poll"), lambda: True)
        self.assertEqual(self.events, ["manual", "handoff"])

    def test_repeat_during_connection_is_new_activity_even_on_stale_key(self):
        self.policy.prime(lambda key: key == 70)
        self.policy.keyboard(DOWN, 70, 0)
        self.wait(5 * QUIET_NS)
        self.assertEqual(self.events, ["manual"])
        self.policy.keyboard(UP, 70, 0)
        self.wait()
        self.assertEqual(self.events, ["manual", "handoff"])

    def test_single_initial_function_key_needs_quiet_but_no_synthetic_release(self):
        for key in set(range(0x70, 0x88)) - {F8, F9, F10}:
            with self.subTest(key=key):
                self.new_grant()
                self.policy.prime(lambda k: k == key)
                self.wait(QUIET_NS - 1)
                self.assertEqual(self.events, ["manual"])
                self.now += 1
                self.policy.check(lambda k: k == key, lambda: True)
                self.assertEqual(self.events, ["manual", "handoff"])

    def test_function_key_repeat_during_or_after_connection_reclaims_control(self):
        for during in (False, True):
            self.new_grant()
            self.policy.prime(lambda k: k == 0x87)
            if not during:
                self.wait()
            self.policy.keyboard(DOWN, 0x87, 0)
            self.wait(5 * QUIET_NS)
            self.assertEqual(self.events[-1], "manual")
            self.policy.keyboard(UP, 0x87, 0)
            self.wait()
            self.assertEqual(self.events[-1], "handoff")

    def test_initial_function_chords_buttons_and_local_controls_stay_protected(self):
        for keys in ({0x70, 0x71}, {0x87, CTRL}, {0x87, 1}, {0x87, 6}, {0x87, F9},
                     {CTRL}, {ALT}, {0x5B}, {0x5C}, {0x5D}, {F9}, {F8}, {F10}):
            with self.subTest(keys=keys):
                self.new_grant()
                self.policy.prime(keys.__contains__)
                self.wait(5 * QUIET_NS)
                if F10 in keys:
                    self.assertEqual(self.events, ["revoke"])
                else:
                    self.assertEqual(self.events, ["pause", "manual"] if F8 in keys else ["manual"])

    def test_protect_entire_shortcut_with_modifiers_menu_or_function_keys(self):
        for shortcut in (CTRL, ALT, 0x5D, 0x70, 0x87):
            with self.subTest(shortcut=shortcut):
                self.events.clear()
                self.policy.prime(lambda k: k in {shortcut, 70})
                self.wait()
                self.policy.keyboard(UP, shortcut, 0)
                self.wait()
                self.assertEqual(self.events, ["manual"])
                self.policy.keyboard(UP, 70, 0)
                self.wait()
                self.assertEqual(self.events, ["manual", "handoff"])

    def poll(self, down=lambda _: False, active=lambda: True, ms=CHECK_MS):
        self.now += ms * 1_000_000
        self.policy.check(down, active)

    def test_lost_releases_require_two_spaced_checks_and_a_new_quiet_interval(self):
        p = self.policy
        p.keyboard(DOWN, 70, 0)
        p.mouse(0x20B, 0, 2)
        probes = []
        self.poll(lambda key: probes.append(key) or key == 6)
        self.poll(lambda key: self.fail("early poll"), ms=CHECK_MS - 1)
        self.poll(lambda key: probes.append(key) or key == 6, ms=1)
        self.poll(lambda key: probes.append(key) or key == 6, ms=5000)
        self.assertEqual(sorted(probes), [6, 6, 6, 70, 70])
        self.poll()
        self.wait()
        self.assertEqual(self.events, ["manual"])
        self.poll()
        self.wait(QUIET_NS - 1)
        self.assertEqual(self.events, ["manual"])
        self.wait(1)
        self.assertEqual(self.events, ["manual", "handoff"])

    def test_desktop_switch_before_or_during_poll_breaks_release_evidence(self):
        for change in ((False,), (True, False)):
            with self.subTest(active=change):
                self.events.clear()
                self.policy.keyboard(DOWN, CTRL, 0)
                self.poll()
                checks = iter(change)
                self.poll(active=lambda: next(checks))
                self.poll()
                self.wait(5 * QUIET_NS)
                self.assertEqual(self.events, ["manual"])
                self.poll()
                self.poll(ms=1000)
                self.assertEqual(self.events, ["manual", "handoff"])

    def test_reentrant_key_event_invalidates_same_key_poll(self):
        self.policy.keyboard(DOWN, 70, 0)
        self.poll()
        self.poll(lambda key: self.policy.keyboard(DOWN, key, 0))
        self.poll()
        self.wait()
        self.assertEqual(self.events, ["manual"])
        self.poll()
        self.wait()
        self.assertEqual(self.events, ["manual", "handoff"])

    def test_missed_hotkey_release_does_not_resume_on_repeat_after_poll(self):
        self.policy.prime(lambda key: key == F9)
        self.poll()
        self.poll()
        self.assertNotIn("resume", self.events)
        self.policy.keyboard(DOWN, F9, 0x10)
        self.policy.keyboard(DOWN, F9, 0)
        self.assertNotIn("resume", self.events)
        self.policy.keyboard(UP, F9, 0)
        self.policy.keyboard(DOWN, F9, 0)
        self.assertEqual(self.events.count("resume"), 1)

    def test_consumed_hotkey_cannot_toggle_mic_twice_on_auto_repeat(self):
        self.policy.keyboard(DOWN, CTRL, 0)
        self.policy.keyboard(DOWN, ALT, 0)
        self.policy.keyboard(DOWN, F8, 0)
        for _ in range(3):
            self.poll(lambda k: k in (CTRL, ALT))
        self.policy.keyboard(DOWN, F8, 0)
        self.assertEqual(self.events, ["manual", "toggle_audio"])

    def test_preexisting_modifier_and_mouse_need_real_releases(self):
        for modifier in (0xA0, CTRL, ALT, 0x5B):
            with self.subTest(modifier=modifier):
                self.events.clear()
                p = self.policy
                p.prime(lambda k: k in {modifier, 1})
                self.wait()
                p.keyboard(UP, modifier, 0)
                p.mouse(0x202, 1)
                self.wait()
                self.assertEqual(self.events, ["manual"])
                p.mouse(0x202, 0)
                self.wait()
                self.assertEqual(self.events, ["manual", "handoff"])

    def test_buttons_drag_wheel_and_new_activity_reset_quiet_interval(self):
        p = self.policy
        for down, up, button in ((0x201, 0x202, 0), (0x204, 0x205, 0),
                                 (0x207, 0x208, 0), (0x20B, 0x20C, 1), (0x20B, 0x20C, 2)):
            self.events.clear()
            self.assertFalse(p.mouse(down, 0, button))
            p.mouse(0x200, 0)
            self.wait()
            p.mouse(up, 0, button)
            self.wait(QUIET_NS - 1)
            p.mouse(0x20A, 0)
            self.wait(1)
            self.assertEqual(self.events, ["manual"])
            self.wait()
            self.assertEqual(self.events, ["manual", "handoff"])

    def test_injected_inputs_neither_control_nor_extend_idle(self):
        p = self.policy
        for flags in (0x10, 0x02, 0x12):
            for key in (70, F8, F9, F10, CTRL, ALT):
                self.assertFalse(p.keyboard(DOWN, key, flags))
        for flags in (1, 2, 3):
            p.mouse(0x201, flags)
        self.assertEqual(self.events, [])
        p.mouse(0x200, 0)
        self.wait(QUIET_NS - 1)
        p.mouse(0x200, 1)
        p.keyboard(DOWN, 70, 0x10)
        self.wait(1)
        self.assertEqual(self.events, ["manual", "handoff"])
