"""Portable, device-free contract matrix. No native input, capture or sockets."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from client.app._session import SessionView
from tests.windows_input.fakes import BASIC_INPUT
from client.input import InputExecutor, InputLimits, InputOptions, Uncertain
from client.input.contract import Binding, decode as decode_action
from client.input.geometry import DisplayMap, MappedBinding, RelativeMotion
from client.input.queue import InputQueue
from client.input.runner import Job, Runner
from client.input.scheduler import Scheduler
from client.input.stream import Work, fingerprint
from client.platform import BackendCapabilities
from client.platform.windows.input import WindowsDevice
from client.session.device import run_device
from client.session.offer import desktop_offer
from client.media.streams import managed_stream
from server.actions.desktop import Desktop
from shared.protocol.desktop import DesktopProfile, DesktopOffer
from shared.protocol.failures import HandshakeRejected, Rejection
from shared.protocol.preferences import Preferences
from shared.wire import decode, encode
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_actions import command
from tests.windows_input.test_windows import API, RIGHT
from tests.windows_input.fakes import Device
from .test_combinations import catalog
from .test_platform_backend import Portable
from .test_timed_actions import EXTENDED, TIMED, commands, fragment
from .test_windows_session import Connection

TARGETS = (("windows", "win32"), ("macos", "screen-capture-kit"),
           ("linux", "x11"), ("linux", "wayland"))
FRAME = view(10).source
SCREEN = ((0, 0, FRAME.width, FRAME.height),)
BOUND = Binding.make(FRAME, SCREEN)


def sample(platform, *, timed=True, extra=(), grant=GRANT):
    options = replace(TIMED, platform=platform, timeline=timed, extra_keys=extra)
    profile = DesktopProfile(platform, "display", "short_js",
                             timed, extra_keys=extra)
    offer = desktop_offer(grant, SCREEN, options, profile=profile)
    return offer, options, Desktop(SCOPE, options=EXTENDED, profile=profile)


class PlatformContract(unittest.TestCase):
    def test_independent_backend_and_grant(self):
        for os, backend in TARGETS:
            with self.subTest(backend=backend):
                cap = BackendCapabilities(os, backend, frozenset({"display"}), frozenset({"local_stop"}))
                video = replace(GRANT, audio=False, input=False, overlay=False)
                cap.validate(sample(os, grant=video)[0])
                with self.assertRaisesRegex(PermissionError, "input"):
                    cap.validate(sample(os, grant=replace(video, input=True))[0])
                with self.assertRaisesRegex(PermissionError, "local_stop"):
                    replace(cap, features=frozenset()).validate(sample(os, grant=video)[0])
                with self.assertRaisesRegex(PermissionError, "target"):
                    replace(cap, targets=frozenset({"window"})).validate(sample(os, grant=video)[0])

    def test_native_hooks_required_before_worker_start(self):
        with self.assertRaisesRegex(TypeError, "authorization"):
            InputExecutor.native(GRANT, object())

    def test_keyboard_with_and_without_timing(self):
        for os, backend in TARGETS:
            for timed in (False, True):
                with self.subTest(backend=backend, timed=timed):
                    offer, options, desk = sample(os, timed=timed, extra=("comma",))
                    key = offer.device_profile.primary_modifier + "+comma"
                    tool = fragment(f"key('{key}')")
                    action, = commands(desk, tool)
                    self.assertTrue(decode_action(decode(encode(action)), BOUND, options))
                    self.assertIn("Command_L" if os == "macos" else "Control_L", action.arguments_json)
                    self.assertEqual(offer, decode(encode(offer)))
                    with self.assertRaises(ValueError):
                        decode_action(action, BOUND, replace(options, extra_keys=()))

    def test_screenshot_policy_stays_in_prompt(self):
        _, options, desk = sample("macos")
        action, = commands(desk, fragment("key('cmd+shift+3')"))
        self.assertTrue(decode_action(action, BOUND, options))

    def test_ordered_is_not_timing(self):
        offer, _, _ = sample("linux")
        from server.runtime.session import Endpoint
        for timed in (False, True):
            selected = replace(offer, profile=replace(offer.profile, timeline=timed))
            self.assertTrue(Endpoint.from_offer(selected, scale="auto").actions.stream_actions)
        with self.assertRaises(ValueError):
            InputOptions(platform="linux", timeline=True, timed_keys=False, key_holds=False, mouse_holds=False)
        with self.assertRaises(ValueError):
            replace(offer, key_holds=False, mouse_holds=False, input_ownership=False)

    def test_integer_hz_is_not_an_integer_permission(self):
        offer, _, _ = sample("macos")
        offer = replace(offer, preferences=Preferences("QWEN", "en", 2., False, "fixed", 128))
        packet = json.loads(encode(offer))
        packet[2]["preferences"]["hz"] = 2
        self.assertEqual(decode(json.dumps(packet).encode()), offer)
        for field, key, value in (("grant", "input", 1), ("preferences", "hz", True),
                                  ("preferences", "hz", 2**53 + 1)):
            bad = json.loads(encode(offer))
            bad[2][field][key] = value
            with self.assertRaises((TypeError, ValueError)):
                decode(json.dumps(bad).encode())

    def test_reserved_lane_only_for_owned_releases(self):
        for os, backend in TARGETS:
            mod = "Command_L" if os == "macos" else "Control_L"
            for code in (f"up('{mod}')", f"up('{mod}','Shift')", "release()"):
                for full in (False, True):
                    with self.subTest(backend=backend, code=code, full=full):
                        _, options, desk = sample(os)
                        event, = commands(desk, fragment(code))
                        steps = decode_action(event, BOUND, options)
                        q = InputQueue(InputLimits(capacity=1, frame_age_s=60))
                        if full:
                            q.active["other"] = SimpleNamespace(releases={})
                        now = FRAME.captured_ns + (0 if full else 61_000_000_000)
                        def admit(edges):
                            return q.enqueue(event, fingerprint(event), BOUND, 0, steps, 0,
                                             now=now, presses=edges)
                        self.assertIsNone(admit({})[0])
                        owned = {mod: object(), "Shift_L": object()}
                        work, reason = admit(owned)
                        self.assertIsNone(reason)
                        self.assertTrue(work.reserved and work.owns_releases(owned))
                        self.assertIsNone(admit(owned)[0])
                        owned[mod] = object()
                        self.assertFalse(work.owns_releases(owned))

    def test_release_snapshot_preserves_new_holds_and_new_timers(self):
        for reserved in (True, False):
            with self.subTest(reserved=reserved):
                _, opts, _ = sample("linux")
                device, outcomes = Device(), {}
                stamp = 1
                runner = Runner(device, opts, lambda *_: None, lambda *_: None, clock=lambda: stamp)
                scheduler = Scheduler(runner, lambda w, result: outcomes.update({result.action_id: result}),
                                      clock=lambda: stamp)
                def make(code, cid):
                    _, _, fresh = sample("linux")
                    action, = commands(fresh, fragment(code, cid))
                    job = Job(replace(action, action_id=cid), BOUND, decode_action(action, BOUND, opts), 0)
                    return Work(job)
                def submit(work):
                    scheduler.submit(work)
                    while scheduler.remaining() == 0:
                        scheduler.poll()
                submit(make("key('a',1000)", "old"))
                release = make("release()", "release")
                release.releases = runner.pressed.copy()
                release.reserved = reserved
                submit(make("down('b')", "new"))
                submit(make("key('c',100,{at:200})", "future"))
                submit(release)
                self.assertNotIn("a", runner.pressed)
                self.assertEqual("b" in runner.pressed, reserved)
                self.assertEqual(outcomes["release"].status, "partial" if reserved else "completed")
                stamp += 2_000_000_000
                scheduler.poll()
                self.assertEqual(("down", "c") in device.events, reserved)
                scheduler.cancel("revoked")
                self.assertFalse(runner.pressed)

    def test_snapshot_during_chord_never_leaves_an_orphan_timer(self):
        for second_down in (True, False):
            with self.subTest(second_down=second_down):
                _, options, desk = sample("macos")
                device = Device()
                now = 1
                runner = Runner(device, options, lambda *_: None, lambda *_: None, clock=lambda: now)
                scheduler = Scheduler(runner, lambda *_: None, clock=lambda: now)
                def work_for(code):
                    action, = commands(desk, fragment(code, code))
                    return Work(Job(action, BOUND, decode_action(action, BOUND, options), 0))
                chord = work_for("key('cmd+a',100)")
                scheduler.submit(chord)
                scheduler.poll()
                release = work_for("release()")
                release.releases, release.reserved = runner.pressed.copy(), True
                if second_down:
                    scheduler.poll()
                scheduler.submit(release)
                self.assertNotIn("Command_L", runner.pressed)
                self.assertEqual("a" in runner.pressed, second_down)
                now += 200_000_000
                scheduler.poll()
                self.assertFalse(runner.pressed)
                self.assertFalse(scheduler.queue)
                self.assertEqual(("up", "a") in device.events, second_down)

    def test_no_fractional_drift(self):
        for width in (1920, 2560):
            frame = replace(FRAME, width=width, height=1200)
            rect = (0, 0, width, frame.height)
            mapping = DisplayMap(rect, (-1280, 0, 0, 800))
            b = MappedBinding.from_displays(frame, (rect,), (mapping,))
            self.assertEqual(b.relative((-1279, 1), (0, 2))[0], -1279)
            for dx in (1, -1):
                cursor, motion = [(-100, 10)], RelativeMotion()
                for _ in range(6):
                    motion.move(b, cursor[-1], (dx, 0), cursor.append)
                self.assertEqual(cursor[-1], b.relative(cursor[0], (6*dx, 0)))
                motion.move(b, (-80, 5), (dx, 0), cursor.append)
                self.assertEqual(cursor[-1], b.relative((-80, 5), (dx, 0)))

    def test_stale_voice_notice(self):
        session = SessionView(GRANT, clock=lambda: 1.)
        session.update(video="live", audio="live", paused=True, generation=1)
        session.update(voice_notice="saved", speech_tail="test")
        session.update(audio="TimeoutError")
        session.update(audio="live")
        self.assertFalse(session.snapshot().voice_notice)

    def test_scoped_windows_cursor_lag_never_replays(self):
        for success in (False, True):
            api = API()
            device = WindowsDevice(api=api, monitor=RIGHT)
            device.bind_submit(lambda: None)
            device.check((RIGHT,), "move", (300, 400))
            if success:
                api.cursor = Mock(side_effect=[(200, 300), (300, 400)])
                device.move(300, 400)
            else:
                with self.assertRaises(Uncertain):
                    device.move(300, 400)
            self.assertEqual(len(api.sent), 1)


class StreamLifetime(unittest.IsolatedAsyncioTestCase):
    async def test_preflight_denies_before_open(self):
        backend = Portable()
        video = replace(GRANT, audio=False, overlay=False)
        backend.capabilities = lambda: BackendCapabilities(
            "macos", "screen-capture-kit", frozenset({"display"}), frozenset({"local_stop"}))
        options, service = replace(BASIC_INPUT, platform="macos"), catalog("QWEN")
        opener = AsyncMock()
        for remote, reason in (
                (catalog("QWEN", platforms=("windows",)), Rejection.PLATFORM),
                (replace(service, input=False), Rejection.DENIED)):
            with self.assertRaises(HandshakeRejected) as error:
                await run_device(video, backend, catalog=remote, opener=opener, options=options)
            self.assertEqual(error.exception.reason, reason)
        with self.assertRaisesRegex(PermissionError, "missing local"):
            await run_device(video, backend, catalog=service, opener=opener, options=options)
        self.assertFalse(backend.opened)
        opener.assert_not_awaited()

    async def test_each_backend_opens_only_the_checked_grant(self):
        for os, name in TARGETS:
            with self.subTest(backend=name):
                backend, link = Portable(), Connection()
                backend.describe = lambda _: DesktopProfile(os, "display", "short_js")
                backend.capabilities = lambda: BackendCapabilities(
                    os, name, frozenset({"display"}), frozenset({"local_stop", "input", "manual_priority"}))
                link.commands.send(None)
                opener = AsyncMock(return_value=link)
                video = replace(GRANT, audio=False, overlay=False)
                await run_device(video, backend, catalog=catalog("QWEN"), options=replace(BASIC_INPUT, platform=os),
                                 opener=opener)
                offer, = backend.opened
                opener.assert_awaited_once_with(offer)
                self.assertEqual((offer.device_profile.platform, offer.grant), (os, video))
                backend.closed.assert_awaited_once()
                self.assertTrue(link.closed)

    async def test_plain_and_closable_sources(self):
        class Empty:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        async with managed_stream(Empty()) as stream:
            self.assertEqual([x async for x in stream], [])
        closed = []
        async def generator():
            try:
                yield 1
            finally:
                closed.append(True)
        with self.assertRaises(TimeoutError):
            async with managed_stream(generator()) as stream:
                await anext(stream)
                raise TimeoutError
        self.assertEqual(closed, [True])

        class BrokenClose(Empty):
            async def aclose(self):
                raise OSError("private device name")

        with self.assertRaisesRegex(TimeoutError, "primary") as caught:
            async with managed_stream(BrokenClose()):
                raise TimeoutError("primary")
        self.assertEqual(caught.exception.__notes__, ["media stream close also failed: OSError"])
        with self.assertRaises(OSError):
            async with managed_stream(BrokenClose()):
                pass
