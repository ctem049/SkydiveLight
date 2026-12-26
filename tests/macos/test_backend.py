"""Hardware-free macOS contracts. Safe to run on every platform."""
from dataclasses import replace
import unittest
from unittest.mock import call, patch, Mock
from contextlib import aclosing, nullcontext

from client.app.macos.session import MacSessionView, focus_selected_window
from client.input import InputLimits, InputOptions
from client.input.contract import Refused, TargetChanged, Uncertain
from client.platform.macos.capture import Capture
from client.platform.macos.geometry import Target, Surface
from client.platform.macos.input import CODES, MacDevice, flags
from client.platform.macos.session import MacBackend, check_access, run_macos
from client.session.offer import desktop_offer
from client.session.options import DevicePolicy
from deployment.addresses import Destination
from deployment.macos.connection import check_catalog
from shared.actions.keys import allowed_keys
from shared.events import FrameRef, Grant, Scope
from shared.protocol.desktop import DesktopCatalog, DesktopSupport, DesktopOffer
from shared.protocol.preferences import Preferences
from shared.wire import encode, decode

SCOPE = Scope("macos-check", 1)
GRANT = Grant(SCOPE, True, False, False, False)
MAIN = Surface(1, 0, (0, 0, 1728, 1117), 2)
EXT = Surface(2, 0, (-422, -1440, 2138, 0), 1)
WINDOW = Surface(75, 310, (-300, 40, 340, 400), 2)


def bind(target):
    f = FrameRef(SCOPE, 1, "frame1", 1, *target.rect[2:])
    return target.bind(f, MacBackend(target, "short_js").layout())


class Contracts(unittest.TestCase):
    def test_single_retina_with_negative_origin(self):
        t = Target("window", (WINDOW,))
        self.assertEqual(t.rect, (0, 0, 1280, 720))
        b = bind(t)
        self.assertEqual(b.point(300, 320), (-150, 200))
        self.assertEqual(b.point(1279, 719), (339, 399))
        self.assertEqual(b.relative((0, 100), (30, 20)), (15, 110))
        for p in [(0, 720), (1280, 0), (-1, 23)]:
            with self.assertRaises(ValueError):
                b.point(*p)

    def test_multiple_displays_preserve_edges_and_holes(self):
        b = bind(Target("desktop", (MAIN, EXT)))
        self.assertEqual(b.point(0, 0), (-422, -1440))
        self.assertEqual(b.point(422, 1440), (0, 0))
        with self.assertRaises(ValueError):
            b.point(2500, 1441)
        with self.assertRaises(ValueError):
            Target("desktop", (MAIN, MAIN))

    def test_changed_target_never_falls_back(self):
        with patch("client.platform.macos.geometry.windows", return_value=[replace(WINDOW, pid=311)]):
            with self.assertRaises(TargetChanged):
                Target("window", (WINDOW,)).validate()
        with patch("client.platform.macos.geometry.displays", return_value=(MAIN,)):
            with self.assertRaises(TargetChanged):
                Target("desktop", (MAIN, EXT)).validate()

    def test_offer_round_trip(self):
        config = {"client": {"platform": "macos", "action_protocol": "short_js"}}
        for kind, surfaces in (("window", (WINDOW,)), ("display", (MAIN,)), ("desktop", (MAIN, EXT))):
            for protocol in ("short_js",):
                options = DevicePolicy.from_config(config).select(protocol)
                backend = MacBackend(Target(kind, surfaces), protocol)
                offer = desktop_offer(GRANT, backend.layout(), options, profile=backend.describe(options))
                self.assertIsInstance(offer, DesktopOffer)
                self.assertEqual(offer.profile.timeline, protocol == "short_js")
                self.assertEqual(offer, decode(encode(offer)))
                self.assertEqual(offer.profile.primary_modifier, "cmd")
                with self.assertRaises(ValueError):
                    backend.describe(InputOptions())

    def test_model_capability_and_protocol_are_pinned(self):
        prefs = Preferences("QWEN", "zh", 1., True, "fixed", 128)
        cat = DesktopCatalog(prefs, (), 128, False, False, False,
                             DesktopSupport(("macos",), ("short_js",)))
        route = Destination("QWEN", {})
        check_catalog(cat, route, "short_js", GRANT)
        for denied in ("input", "overlay", "audio"):
            with self.assertRaises(PermissionError):
                check_catalog(cat, route, "short_js", replace(GRANT, **{denied: True}))
        with self.assertRaises(PermissionError):
            check_catalog(cat, route, "legacy")
        with self.assertRaises(PermissionError):
            check_catalog(cat, Destination("DEEPSEEK", {}), "short_js")

    def test_all_keys_and_protected_shortcuts(self):
        self.assertEqual(set(CODES), allowed_keys("macos"))
        self.assertEqual(flags({"Command_L", "Command_R", "Alt_L", "Shift_R", 1}), 0x1A0000)
        self.assertFalse({100, 101, 109} & set(CODES.values()))

    def test_dispatch_is_lazy_and_platform_bound(self):
        from deployment.client import launch
        config = {"network": {}, "client": {"platform": "macos"}}
        with patch("deployment.macos.skydivelight.launch") as api:
            with patch("sys.platform", "win32"), self.assertRaises(ValueError):
                launch(config)
            api.assert_not_called()
            with patch("sys.platform", "darwin"):
                launch(config)
            api.assert_called_once_with(config)


class Submission(unittest.TestCase):
    def setUp(self):
        kit = Mock()
        self.board = kit.NSPasteboard.generalPasteboard.return_value
        self.board.pasteboardItems.return_value = []
        self.board.types.return_value = []
        self.board.stringForType_.return_value = None
        self.board.changeCount.return_value = 0
        self.q = Mock()
        self.enterContext(patch.dict("sys.modules", AppKit=kit, Quartz=self.q,
                                     objc=Mock(autorelease_pool=nullcontext)))
        self.enterContext(patch("client.platform.macos.input.sleep"))
        self.device = MacDevice(Target("desktop", (MAIN,)), 99, allow_paste=True)
        self.permit = Mock()
        self.device.bind_submit(self.permit)
        self.device._context = (MAIN.bounds,), "type", None, (1, 2)
        self.device.check = Mock(return_value=(1, 2))

    def test_revocation_between_focus_check_and_submit_blocks_the_press(self):
        self.permit.side_effect = [None, Refused]
        with self.assertRaises(Refused):
            self.device.down("a")
        self.device.check.assert_called_once()
        self.q.CGEventPost.assert_not_called()
        self.assertFalse(self.device.held)

    def test_revocation_allows_only_one_release_of_an_owned_key(self):
        self.device.down("a")
        self.permit.side_effect = Refused
        with self.assertRaises(Refused):
            self.device.cleanup_up("b")
        self.device.cleanup_up("a")
        with self.assertRaises(Refused):
            self.device.cleanup_up("a")
        self.assertEqual(self.q.CGEventPost.call_count, 2)
        self.assertFalse(self.device.held)

    def test_cursor_moved_just_before_post_cancels_click(self):
        self.device._context = (MAIN.bounds,), "button", (10, 20), (1, 2)
        self.device.cursor = Mock(side_effect=[(10, 20), (31, 40)])
        with self.assertRaises(TargetChanged):
            self.device.down(1)
        self.q.CGEventPost.assert_not_called()
        self.assertFalse(self.device.held)

    def test_failed_matching_release_is_not_a_retryable_refusal(self):
        self.q.CGEventPost.side_effect = [None, OSError]
        with self.assertRaises(Uncertain):
            self.device._pair(object(), object(), 0)
        self.assertTrue(self.device.cleanup_failed)
        self.assertEqual(self.q.CGEventPost.call_count, 2)

    def test_release_clears_command_at_hid_tap(self):
        press, release = object(), object()
        self.q.CGEventCreateKeyboardEvent.side_effect = [press, release]
        self.assertTrue(self.device.paste("test", Mock()))
        self.assertEqual(self.q.CGEventCreateKeyboardEvent.call_args_list,
                         [call(None, CODES["v"], True), call(None, CODES["v"], False)])
        self.assertEqual(self.q.CGEventSetFlags.call_args_list, [call(press, 1 << 20), call(release, 0)])
        self.assertEqual(self.q.CGEventPost.call_args_list,
                         [call(self.q.kCGHIDEventTap, press), call(self.q.kCGHIDEventTap, release)])

    def test_display_paste_and_cleanup_stay_with_checked_process(self):
        self.device.target = Target("display", (MAIN,))
        q = self.q
        q.CGEventGetType.side_effect = [q.kCGEventKeyDown, q.kCGEventKeyUp] * 2
        self.assertTrue(self.device.paste("test", Mock()))
        self.device.down("a")
        self.device._context = None
        self.permit.side_effect = Refused
        self.device.cleanup_up("a")
        self.assertEqual([post.args[0] for post in q.CGEventPostToPid.call_args_list], [1] * 4)
        q.CGEventPost.assert_not_called()

    def test_no_press_or_clipboard_change_without_release(self):
        self.q.CGEventCreateKeyboardEvent.side_effect = [object(), None]
        self.assertFalse(self.device.paste("test", Mock()))
        self.q.CGEventPost.assert_not_called()
        self.board.clearContents.assert_not_called()


class PointerDelivery(unittest.TestCase):
    def setUp(self):
        self.q = Mock()
        self.enterContext(patch.dict("sys.modules", Quartz=self.q))
        self.wait = self.enterContext(patch("client.platform.macos.input.sleep"))
        self.now = self.enterContext(patch("client.platform.macos.input.monotonic", return_value=1.001))
        self.device = MacDevice(Target("display", (MAIN,)), 99)
        self.device.destination = (400, 200), 1.
        self.device.cursor = Mock()

    def test_delayed_move_only_polls_the_cursor(self):
        self.device.cursor.side_effect = [(100, 100), (400, 201)]
        self.assertEqual(self.device._pointer((MAIN.bounds,), "button", None), (400, 201))
        self.wait.assert_called_once_with(.0005)
        self.q.CGEventPost.assert_not_called()

    def test_wrong_position_still_cancels_after_the_short_wait(self):
        self.device.cursor.return_value = (120, 130)
        self.now.side_effect = [1.001, 1.002, 1.041]
        with self.assertRaises(TargetChanged):
            self.device._pointer((MAIN.bounds,), "scroll", None)
        self.wait.assert_called_once()
        self.q.CGEventPost.assert_not_called()

    def test_first_move_from_outside_the_window_waits_for_an_authorized_hit(self):
        self.device.cursor.side_effect = [(-1, 100), (400, 200)]
        self.assertEqual(self.device._pointer((MAIN.bounds,), "button", None), (400, 200))
        self.wait.assert_called_once()
        self.q.CGEventPost.assert_not_called()

    def test_explicit_points_and_unrequested_movement_never_retry(self):
        with self.assertRaises(TargetChanged):
            self.device._pointer((MAIN.bounds,), "button", (100, 100))
        self.device.destination = None
        self.device.cursor.return_value = (-1, 100)
        with self.assertRaises(Refused):
            self.device._pointer((MAIN.bounds,), "button", None)
        self.wait.assert_not_called()
        self.q.CGEventPost.assert_not_called()


class WindowFocus(unittest.TestCase):
    indicator = Surface(76, WINDOW.pid, (-292, 44, -240, 64), 2)

    def check(self, rows, frame, *, pid=WINDOW.pid, kind="type", point=None):
        kit = Mock()
        kit.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier.return_value = pid
        with patch.dict("sys.modules", AppKit=kit, Quartz=Mock(), objc=Mock(autorelease_pool=nullcontext)), \
                patch("client.platform.macos.input.windows", return_value=iter(rows)), \
                patch("client.platform.macos.input.focused_frame", return_value=frame):
            device = MacDevice(Target("window", (WINDOW,)), 42)
            return device.check((WINDOW.bounds,), kind, point)

    def test_keyboard_uses_focused_document_while_sharing(self):
        for kind in ("type", "key"):
            self.assertEqual(self.check([self.indicator, WINDOW], WINDOW.bounds, kind=kind),
                             (WINDOW.pid, WINDOW.identifier))

    def test_fail_closed_when_focus_cannot_be_verified(self):
        other = replace(WINDOW, identifier=77, bounds=(0, 0, 640, 360))
        for rows, frame in (([WINDOW, other], other.bounds), ([WINDOW], None),
                            ([WINDOW, replace(WINDOW, identifier=78)], WINDOW.bounds),
                            ([replace(WINDOW, identifier=79)], WINDOW.bounds)):
            with self.subTest(rows=rows), self.assertRaises(TargetChanged):
                self.check(rows, frame)
        with self.assertRaises(TargetChanged):
            self.check([WINDOW], WINDOW.bounds, pid=WINDOW.pid + 1)

    def test_pointer_still_rejects_obstructed_points(self):
        with self.assertRaises(TargetChanged):
            self.check([self.indicator, WINDOW], WINDOW.bounds, kind="button", point=(-290, 51))

    def test_pointer_can_follow_typing_in_the_same_window(self):
        rows = [self.indicator, WINDOW]
        self.assertEqual(self.check(rows, WINDOW.bounds, kind="move", point=(-120, 100)),
                         self.check(rows, WINDOW.bounds, kind="type"))

    def test_display_typing_cannot_continue_under_another_window(self):
        front = replace(WINDOW, bounds=(100, 100, 500, 400))
        other = replace(front, identifier=100, bounds=(500, 100, 900, 400))
        kit = Mock()
        kit.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier.return_value = front.pid
        with patch.dict("sys.modules", AppKit=kit, Quartz=Mock(), objc=Mock(autorelease_pool=nullcontext)), \
                patch("client.platform.macos.input.windows", return_value=[other, front]), \
                patch("client.platform.macos.input.focused_frame", return_value=front.bounds), \
                patch.object(Target, "validate"):
            device = MacDevice(Target("display", (MAIN,)), 42)
            token = device.check((MAIN.bounds,), "type", None)
            self.assertEqual(device.check((MAIN.bounds,), "move", (200, 200)), token)
            self.assertNotEqual(device.check((MAIN.bounds,), "move", (600, 200)), token)
            self.assertNotEqual(device.check((MAIN.bounds,), "move", (900, 700)), token)

    def test_display_refuses_missing_ambiguous_offscreen_and_straddling_focus(self):
        front = replace(WINDOW, bounds=(100, 100, 500, 400))
        kit = Mock()
        kit.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier.return_value = front.pid
        with patch.dict("sys.modules", AppKit=kit, Quartz=Mock(), objc=Mock(autorelease_pool=nullcontext)), \
                patch("client.platform.macos.input.windows") as visible, \
                patch("client.platform.macos.input.focused_frame") as focus, patch.object(Target, "validate"):
            device = MacDevice(Target("display", (MAIN,)), 42)
            device.bind_submit(Mock())
            for bounds in (None, front.bounds, (10, -600, 200, -100), (10, -10, 200, 300)):
                visible.return_value = [front, replace(front, identifier=101, bounds=bounds or EXT.bounds)]
                for kind in ("key", "type"):
                    focus.return_value = bounds
                    with self.subTest(kind=kind, bounds=bounds), self.assertRaises(TargetChanged):
                        device.check((MAIN.bounds,), kind, None)
            outside = replace(front, identifier=101, bounds=(10, -600, 200, -100))
            visible.return_value = [front, outside]
            focus.return_value = front.bounds
            device.check((MAIN.bounds,), "key", None)
            focus.return_value = outside.bounds
            with self.assertRaises(TargetChanged):
                device.down("a")
            device.q.CGEventPost.assert_not_called()
            device.q.CGEventPostToPid.assert_not_called()

    def test_display_control_requires_accessibility_but_view_only_does_not(self):
        target = Target("display", (MAIN,))
        with patch.dict("sys.modules", Quartz=Mock()), patch("client.platform.macos.session.native") as api:
            api().skydivelight_accessibility.return_value = 0
            check_access(GRANT, target, False)
            api().skydivelight_accessibility.assert_not_called()
            with self.assertRaises(PermissionError):
                check_access(replace(GRANT, input=True), target, False)
            api().skydivelight_accessibility.assert_called_once_with(0)

    def test_handoff_only_to_one_unchanged_surface(self):
        target = Target("window", (WINDOW,))
        with patch("client.app.macos.session.windows") as visible, \
                patch("client.app.macos.session.raise_window", return_value=True) as activate:
            for rows in ([], [replace(WINDOW, pid=42)], [replace(WINDOW, identifier=79)],
                         [WINDOW, replace(WINDOW, identifier=80)]):
                visible.return_value = rows
                self.assertFalse(focus_selected_window(target))
            activate.assert_not_called()
            visible.return_value = [self.indicator, WINDOW]
            self.assertTrue(focus_selected_window(target))
            activate.assert_called_once_with(WINDOW)

    def test_input_hint_expires(self):
        clock = Mock(return_value=1)
        view = MacSessionView(replace(GRANT, input=True), clock=clock)
        view.update(input_issue="partial")
        self.assertEqual(view.input_detail(view.snapshot()), "动作部分完成")
        view.update(input_issue="not_sent", input_reason="pointer outside authorized area")
        self.assertIn("光标或目标超出授权范围", view.input_detail(view.snapshot()))
        view.update(input_issue="failed", input_reason="private target details")
        self.assertNotIn("private target details", view.input_detail(view.snapshot()))
        clock.return_value = 6
        self.assertFalse(view.input_detail(view.snapshot()))


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.api = Mock()
        self.api.skydivelight_video.return_value = 42
        self.api.skydivelight_audio.return_value = 12
        self.api.skydivelight_clock.return_value = 0
        self.api.skydivelight_read_at.return_value = 1
        self.target = Target("display", (Surface(3, 0, (0, 0, 320, 180), 1),))

    async def test_transport_respects_target_and_explicit_source(self):
        prefs = Preferences("QWEN", "zh", 1., True, "fixed", 128)
        options = InputOptions(platform="macos")
        for target, settings, expected in (
            (Target("display", (MAIN,)), {}, "canvas"),
            (Target("display", (MAIN,)), {"transport": "source"}, "source"),
            (Target("desktop", (MAIN, EXT)), {}, "canvas"),
            (Target("window", (WINDOW,)), {"transport": "canvas"}, "source"),
        ):
            backend = MacBackend(target, "short_js")
            with patch("client.platform.macos.session.run_device") as run:
                await run_macos(GRANT, backend, opener=Mock(), options=options, view=MacSessionView(GRANT),
                                settings=settings, preferences=prefs, bind_local=Mock())
                self.assertEqual(run.await_args.kwargs["transport"], expected)

    async def test_retina_canvas_preserves_source_and_mapping(self):
        target = Target("display", (MAIN,))
        backend = MacBackend(target, "short_js")
        options = InputOptions(platform="macos")
        offer = desktop_offer(GRANT, backend.layout(), options, profile=backend.describe(options))
        for scale, size in (("fixed", (1920, 1080)), ("1/3", (1152, 768))):
            prefs = Preferences("QWEN", "zh", 1., True, scale, 128)
            selected = replace(offer, preferences=prefs, transport="canvas")
            with patch.object(Target, "validate"), patch("client.platform.macos.session.Capture"), \
                    patch("client.platform.macos.session.MacDevice"), patch("client.platform.native.InputExecutor"), \
                    patch("client.platform.macos.session.check_access"):
                desktop = backend.open(selected, options, InputLimits())
            self.assertEqual(desktop.encoder.encoded_size(3456, 2234), size)
            self.assertEqual(desktop.encoder.display.bounds, (0, 0, 3456, 2234))
            self.assertEqual(bind(target).point(3455, 2233), (1727, 1116))

    async def test_read_only_and_new_epoch(self):
        cap = Capture(GRANT, self.target, 30, None, api=self.api)
        with self.assertRaises(PermissionError):
            await anext(cap.samples(GRANT))
        with self.assertRaises(PermissionError):
            await anext(cap.frames(replace(GRANT, scope=Scope("other", 1))))
        self.api.skydivelight_audio.assert_not_called()
        self.api.skydivelight_video.assert_not_called()

    async def test_native_failure_keeps_panel_visible_and_reports_stage(self):
        with patch.object(Target, "validate"):
            for code, hint in ((-2, "权限"), (-3, "目标"), (-4, "启动"), (-5, "中断"), (-6, "尺寸")):
                cap = Capture(GRANT, self.target, 12, None, api=self.api)
                self.api.skydivelight_read_at.return_value = code
                with self.assertRaises((OSError, TargetChanged)) as failure:
                    await anext(cap.frames(GRANT))
                view = MacSessionView(GRANT)
                view.update(video=type(failure.exception).__name__)
                self.assertEqual(view.snapshot().video, "error")
                self.assertIn(hint, view.video_detail)
                self.assertFalse(view.should_hide_panel(view.snapshot()))
        self.assertEqual(self.api.skydivelight_close.call_count, 5)

    async def test_hide_only_after_first_successful_frame_and_only_once(self):
        for first in ("sent", "live"):
            view = MacSessionView(GRANT)
            self.assertFalse(view.should_hide_panel(view.snapshot()))
            view.update(video=first)
            self.assertTrue(view.should_hide_panel(view.snapshot()))
            view.update(video="live")
            self.assertFalse(view.should_hide_panel(view.snapshot()))
        view = MacSessionView(GRANT)
        view.stop()
        view.update(video="sent")
        self.assertFalse(view.should_hide_panel(view.snapshot()))

    async def test_stop_closes_once_and_prevents_reopen(self):
        cap = Capture(GRANT, self.target, 30, None, api=self.api)
        with patch.object(Target, "validate"):
            async with aclosing(cap.frames(GRANT)) as frames:
                ref, raw = await anext(frames)
                self.assertEqual(cap.rect_for(ref), raw.rect)
                self.assertIsNone(cap.rect_for(replace(ref, seq=8)))
                cap.stop()
                cap.stop()
            with self.assertRaises(StopAsyncIteration):
                await anext(cap.frames(GRANT))
        self.api.skydivelight_close.assert_called_once_with(42)

    async def test_audio_timestamp_jitter_does_not_restart_microphone(self):
        from transport.media import Sender, metadata
        from shared.events import Audio

        grant = replace(GRANT, audio=True)
        cap = Capture(grant, self.target, 30, "mic-1", api=self.api)
        slots = [(1, 60_000_000), (2, 59_500_000), (3, 80_000_000),
                 (4, 30_000_000), (5, 120_000_000), (6, 120_000_001)]
        with patch.object(cap, "_read", side_effect=slots):
            async with aclosing(cap.samples(grant)) as source:
                rows = [await anext(source) for _ in range(5)]
        self.assertEqual([(stamp, b.seq, b.discontinuity) for stamp, b in rows],
                         [(60_000_000, 1, 0), (60_020_834, 2, 4), (80_000_000, 3, 0),
                          (120_000_000, 5, 1), (120_020_834, 6, 4)])
        sender = Sender("audio")
        for stamp, b in rows:
            packet = Audio(grant.scope, b.seq, stamp, 20_000_000, b"opus", discontinuity=b.discontinuity)
            tick, descriptor = sender.describe(packet)
            decoded, _, full_tick, _ = metadata(descriptor)
            self.assertEqual((tick, decoded), (full_tick, replace(packet, data=b"")))
        self.api.skydivelight_close.assert_called_once_with(12)
        self.api.skydivelight_audio.assert_called_once_with(b"mic-1")

    async def test_muting_never_changes_device(self):
        grant = replace(GRANT, audio=True)
        cap = Capture(grant, self.target, 30, "mic-1", api=self.api)
        async with aclosing(cap.samples(grant)) as source:
            _, block = await anext(source)
            self.assertEqual(len(block), 1920)
            cap.stop_audio()
            self.assertFalse(cap.closed)
        self.api.skydivelight_close.assert_called_once_with(12)
        self.api.skydivelight_audio.assert_called_once_with(b"mic-1")
