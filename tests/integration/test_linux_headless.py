"""Pure fixtures plus the real shared codec and queue. Never opens a native display."""
import asyncio
import os
from dataclasses import replace
from importlib.util import find_spec
from threading import Event
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest import TestCase, IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

from client.input.contract import Interrupted, Refused, TargetChanged, Uncertain
from client.platform.linux.backend import X11Backend
from client.platform.linux.capture import Capture, PCM_HEADER, PCM_SIZE, VirtualAudio
from client.platform.linux.input import Device, keymap
from client.platform.linux.owner import Allocation, Target
from client.platform.linux.shm import Segment
from client.platform.linux.x11 import Root, ScreenReader
from client.session.headless import run_headless
from deployment.x11 import selection
from shared.events import Action, Basis, MediaStatus, Receipt
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from tests.server.fakes import GRANT
from tests.server.test_live import until
from .test_windows_session import Connection

TARGET = Target(":37", 512, 384)
CONFIG = {"client": {"platform": "linux", "target": "display"}}
APPROVED = replace(GRANT, audio=False, overlay=False)
requires_rtc = skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and find_spec("av") and find_spec("cryptography"),
                          "requires isolated RTC, PyAV and test certificates")


class Owner:
    def __init__(self):
        self.target = TARGET
        self.stopped = Event()
        self.emit = self.failure = None

    def check(self):
        if self.stopped.is_set():
            raise PermissionError

    def bind(self, emit):
        self.check()
        self.emit = emit

    def revoke(self, error=None):
        if self.stopped.is_set():
            return
        self.failure = error
        self.stopped.set()
        if self.emit:
            self.emit("revoke")


class Link:
    def __init__(self, owner):
        self.owner = owner
        self.server = (10, 10, 10)
        self.root = Root(30, 40, 24, 512, 384)
        self.close = Mock()
        self.check = owner.check


class Keys:
    def __init__(self, link):
        self.link = link
        self.focus = Mock(return_value=300)
        self.pointer = Mock(return_value=NS(root_x=5, root_y=3, mask=0))
        self.check_free = Mock()
        self.mapping = {97: (38, 0), 65: (38, 1), 0xffe1: (50, 0), 0xff51: (113, 0)}
        self.events = []

    def send(self, *args):
        self.events.append(args)


class Admission(TestCase):
    def test_packaged_config_and_effective_grant(self):
        from pathlib import Path
        from deployment.config import load
        from deployment.addresses import destinations

        config = load(Path(__file__).resolve().parents[2] / "deployment/examples/x11-client.toml")
        choice = selection(config, TARGET, "QWEN")
        self.assertIn(None, destinations(config))
        self.assertFalse(choice.options.type_paste)
        self.assertFalse(choice.manual_priority)
        choice.configured(config)
        config["client"]["manual_priority"] = True
        with self.assertRaises(ValueError):
            choice.configured(config)

    def test_no_paste_is_the_device_default_and_explicit_requests_do_not_silently_downgrade(self):
        from client.session.options import DevicePolicy
        with patch.object(DevicePolicy, "from_config", wraps=DevicePolicy.from_config) as parse:
            choice = selection(CONFIG, TARGET, "QWEN")
            choice.configured(CONFIG)
            parse.assert_called_once()
        self.assertFalse(choice.options.type_paste)
        with self.assertRaisesRegex(ValueError, "paste"):
            selection(CONFIG | {"input": {"type_paste": True}}, TARGET, "QWEN")
        with self.assertRaisesRegex(ValueError, "approved"):
            choice.configured(CONFIG | {"input": {"type_paste": 0}})

    def test_sample_route_refuses_unlisted_platform_audio_and_input(self):
        from itertools import product
        from pathlib import Path
        from client.session.device import prepare_offer
        from client.session.options import SessionCallbacks
        from deployment.config import load
        from deployment.server import Rejection, rejection

        examples = Path(__file__).resolve().parents[2] / "deployment/examples"
        client = load(examples / "x11-client.toml")
        server = load(examples / "desktop-server.toml")["server"]
        catalog = DesktopCatalog(
            Preferences("QWEN", "en", 1., True, "fixed", 128), ("thinking",), 256, True, True, False,
            DesktopSupport(("linux",), ("short_js",)))
        for keys, audio in product((False, True), repeat=2):
            with self.subTest(keys=keys, audio=audio):
                grant = replace(APPROVED, input=keys, audio=audio)
                config = client
                choice = selection(config, TARGET, "QWEN")
                plan = choice.plan(grant, choice.configured(config))
                backend = X11Backend(Owner(), grant, choice, audio=object() if audio else None)
                offer = prepare_offer(grant, backend, plan.options, plan, SessionCallbacks(),
                                      catalog.defaults, catalog, (choice.profile, choice.monitors))
                self.assertEqual(offer.clear_queue, keys)
                self.assertFalse(offer.manual_priority)
                self.assertEqual(plan.audio_enabled, audio)
                allowed = server | dict(platforms=["linux"], allow_input=keys,
                                        asr_socket="fixture" if audio else "")
                cases = (
                    (allowed | dict(platforms=["windows"]), None),
                    (allowed, None),
                    (allowed | dict(allow_input=False), Rejection.DENIED if keys else None),
                    (allowed | dict(asr_socket=""), Rejection.AUDIO if audio else None),
                    (allowed | dict(action_protocols=["legacy"]), None),
                )
                for rules, expected in cases:
                    self.assertEqual(rejection(rules, {"bound"}, "bound", offer), expected)
                self.assertEqual(rejection(allowed, {"bound"}, "other", offer), Rejection.DENIED)

    def test_explicit_display_only_no_desktop_fallback(self):
        self.assertEqual(TARGET, Target(":37.0", 512, 384))
        for display in ("", "localhost:1", ":37.1", ":0037", ":37\n", "env", ":1/2"):
            with self.subTest(display=display), self.assertRaises(ValueError):
                Target(display, 1, 2)
        for field, value in (("platform", "windows"), ("target", "window"),
                             ("microphone", "default"), ("manual_priority", True)):
            with self.subTest(field=field), self.assertRaises((ValueError, PermissionError)):
                selection({"client": CONFIG["client"] | {field: value}}, TARGET, "QWEN")
        with self.assertRaises(ValueError):
            selection(CONFIG | {"input": {"type_paste": True}}, TARGET, "QWEN")

    def test_catalog_cannot_add_audio_or_grants(self):
        choice = selection(CONFIG, TARGET, "QWEN")
        with self.assertRaises(PermissionError):
            X11Backend(Owner(), APPROVED, choice, audio=Mock())
        with self.assertRaises(PermissionError):
            X11Backend(Owner(), replace(APPROVED, audio=True), choice)
        with self.assertRaises(PermissionError):
            X11Backend(Owner(), replace(APPROVED, overlay=True), choice)

    def test_root_masks_depth_stride_and_identity(self):
        visual = NS(visual_id=40, _class=4, red_mask=0xff0000, green_mask=0xff00, blue_mask=255)
        screen = NS(root=30, root_depth=24, width_in_pixels=512, height_in_pixels=384,
                    root_visual=40, allowed_depths=[NS(visuals=[visual])])
        fmt = NS(depth=24, bits_per_pixel=32, scanline_pad=32)
        setup = NS(roots=[screen], image_byte_order=0, pixmap_formats=[fmt])
        root = Root.inspect(setup, TARGET)
        self.assertEqual(root, Link(Owner()).root)
        for arg in ((24, 40, root.size + 4), (32, 40, root.size), (24, 39, root.size)):
            with self.assertRaises(TargetChanged):
                root.validate(*arg)
        for obj, key, value in ((fmt, "scanline_pad", 64), (screen, "width_in_pixels", 513),
                                (visual, "blue_mask", 0xff0000), (setup, "image_byte_order", 1)):
            with patch.object(obj, key, value), self.assertRaises((TargetChanged, ValueError)):
                Root.inspect(setup, TARGET)

    def test_getimage_fallback_keeps_original_display_and_rechecks(self):
        link = Link(Owner())
        link.check = Mock()
        link.extension = Mock(return_value=False)
        link.core, link.connection = Mock(), Mock()
        raw = bytes(range(256)) * (link.root.size // 256)
        link.connection.wait_for_reply.return_value = NS(
            unpack=lambda _: (24, link.root.size // 4, 40), buf=bytes(32) + raw)
        reader = ScreenReader(link)
        self.assertEqual(reader.mode, "get_image")
        self.assertEqual(reader.read(), raw)
        self.assertEqual(link.check.call_count, 2)
        link.core.GetImage.assert_called_once_with(2, 30, 0, 0, 512, 384, 0xffffffff)


class ResourceOwnership(TestCase):
    def test_owner_revoke_and_one_shot_lock(self):
        import stat
        owner = "client.platform.linux.owner"
        with (patch.dict("sys.modules", fcntl=NS(fcntl=lambda *_: 0, F_GETFL=3)),
              patch(owner + ".os", O_RDONLY=0, O_ACCMODE=3) as filesystem,
              patch(owner + ".socket") as sockets, patch(owner + ".select") as selector,
              patch.object(Target, "identity", return_value=(5, 6, 7)) as identity):
            filesystem.fstat.return_value.st_mode = stat.S_IFIFO
            for reason in ("stop", "replace"):
                with self.subTest(reason=reason):
                    identity.return_value = (5, 6, 7)
                    guard = sockets.socket.return_value = Mock()
                    pending = selector.poll.return_value = Mock()
                    pending.poll.return_value = []
                    calls, received = [], Event()

                    def emit(event):
                        calls.append(event)
                        received.set()

                    with Allocation(TARGET, 2000) as lease:
                        lease.bind(emit)
                        with self.assertRaises(PermissionError):
                            lease.bind(emit)
                        if reason == "stop":
                            pending.poll.return_value = [(2000, 16)]
                        else:
                            identity.return_value = (5, 8, 7)
                        self.assertTrue(received.wait(2))
                        lease.revoke()
                        with self.assertRaises(PermissionError):
                            lease.check()
                    guard.close.assert_called_once()
                    self.assertEqual(calls, ["revoke"])
                    with self.assertRaises(PermissionError):
                        with lease:
                            self.fail("lease reused")

    def test_closed_pipe_refused_before_binding_device(self):
        import stat
        owner = "client.platform.linux.owner"
        with (patch.dict("sys.modules", fcntl=NS(fcntl=lambda *_: 0, F_GETFL=3)),
              patch(owner + ".os", O_RDONLY=0, O_ACCMODE=3) as filesystem,
              patch(owner + ".socket") as sockets, patch(owner + ".select") as selector,
              patch.object(Target, "identity", return_value=(5, 6, 7))):
            filesystem.fstat.return_value.st_mode = stat.S_IFIFO
            selector.poll.return_value.poll.return_value = [(11, 16)]
            with self.assertRaises(PermissionError):
                with Allocation(TARGET, 11):
                    self.fail("closed pipe accepted")
            sockets.socket.return_value.close.assert_called_once()

    def test_stalled_reader_retains_resources_until_exit_even_if_interrupt_fails(self):
        from client.input import InputLimits
        from client.platform import Desktop
        from client.session.offer import desktop_offer
        choice = selection(CONFIG, TARGET, "QWEN")
        owner = Owner()
        grant = replace(APPROVED, input=False)
        backend = X11Backend(owner, grant, choice)
        offer = desktop_offer(grant, choice.monitors, choice.options, manual_priority=False,
                              profile=choice.profile)
        link, reader = Link(owner), Mock()
        release, closed = Event(), Event()
        link.interrupt = Mock(side_effect=OSError("private display error"))
        link.close.side_effect = closed.set
        source = Mock()
        source.join.side_effect = lambda timeout: release.wait(3) if timeout is None else False
        prefix = "client.platform.linux.backend."
        assembled = Desktop(source, Mock(), Mock(), Mock())
        with (patch(prefix + "Link", return_value=link), patch(prefix + "ScreenReader", return_value=reader),
              patch(prefix + "Capture", return_value=source), patch(prefix + "native_desktop", return_value=assembled)):
            desktop = backend.open(offer, choice.options, InputLimits())
        try:
            with self.assertRaisesRegex(TimeoutError, "capture did not exit") as failure:
                desktop.join(.01)
            self.assertIn("interrupt", str(failure.exception.__notes__))
            self.assertNotIn("private", str(failure.exception.__notes__))
            link.close.assert_not_called()
            reader.close.assert_not_called()
        finally:
            release.set()
        self.assertTrue(closed.wait(2))
        reader.close.assert_called_once()
        link.close.assert_called_once()

    def test_segment_cleanup_on_attach_rejection_or_detach_failure(self):
        class Rejected(Exception):
            pass

        binding = NS(Error=Rejected, shm=NS(key="MIT-SHM"))
        with (patch.dict("sys.modules", xcffib=binding),
              patch("client.platform.linux.shm.CDLL") as loader):
            for rejected in (False, True):
                with self.subTest(rejected=rejected):
                    api = loader.return_value = Mock()
                    api.shmget.return_value, api.shmat.return_value = 150, 42
                    link = Mock()
                    link.root.size = 9000
                    link.connection.generate_id.return_value = 12
                    ext = link.connection.return_value
                    if rejected:
                        ext.AttachChecked.return_value.check.side_effect = Rejected
                        self.assertIsNone(Segment.create(link))
                        ext.DetachChecked.assert_not_called()
                    else:
                        segment = Segment.create(link)
                        api.shmdt.assert_not_called()
                        ext.DetachChecked.return_value.check.side_effect = Rejected
                        with self.assertRaises(Rejected):
                            segment.close()
                        segment.close()
                        ext.DetachChecked.assert_called_once_with(12)
                    api.shmget.assert_called_once_with(0, 9000, 0o600)
                    api.shmctl.assert_called_once_with(150, 0, None)
                    api.shmdt.assert_called_once_with(42)


class Events(TestCase):
    def setUp(self):
        self.api = Keys(Link(Owner()))
        self.device = Device(self.api)
        self.device.bind_submit(Mock())
        self.device.check((TARGET.rect,), "key")

    def test_keyboard_layout_tap_shift_and_relative_focus(self):
        self.assertEqual(keymap(38, NS(keysyms_per_keycode=2, keysyms=[97, 65, 0, 0])),
                         {97: (38, 0), 65: (38, 1)})
        self.device.text("A")
        self.assertEqual(self.api.events, [(2, 50), (2, 38), (3, 38), (3, 50)])
        self.api.focus.return_value += 1
        with self.assertRaises(TargetChanged):
            self.device.down("Left")
        self.assertEqual(len(self.api.events), 4)

    def test_release_only_owned_code_on_revocation(self):
        self.device.down("Left")
        self.api.mapping[0xff51] = (9, 0)
        self.api.link.owner.revoke()
        self.device.cleanup_up("Left")
        with self.assertRaises(Refused):
            self.device.cleanup_up("Left")
        self.assertEqual(self.api.events, [(2, 113), (3, 113)])

    def test_abort_between_shift_and_letter_unwinds_once(self):
        self.device.bind_submit(Mock(side_effect=[None, Interrupted]))
        with self.assertRaises(Interrupted):
            self.device.text("A")
        self.assertEqual(self.api.events, [(2, 50), (3, 50)])

    def test_drag_scroll_and_uncertain_release(self):
        self.device.check((TARGET.rect,), "move", (32, 33))
        self.device.down(1)
        self.device.move(32, 33)
        self.device.up(1)
        self.device.scroll("up")
        self.assertEqual(self.api.events, [(4, 1), (6, 0, 32, 33), (5, 1), (4, 4), (5, 4)])
        with self.assertRaises(Refused):
            self.device.move(512, 33)
        self.device.down(2)
        self.api.send = Mock(side_effect=Uncertain)
        with self.assertRaises(Uncertain):
            self.device.up(2)
        with self.assertRaises(Refused):
            self.device.cleanup_up(2)
        self.api.send.assert_called_once()
        self.assertTrue(self.device.cleanup_failed)


class Streams(IsolatedAsyncioTestCase):
    async def test_capture_loss_stops_input_and_is_distinct_from_owner_stop(self):
        from client.session.options import SessionCallbacks
        choice, owner, peer = selection(CONFIG, TARGET, "QWEN"), Owner(), Connection()
        channel = AsyncMock(pin_preflight=True)
        channel.inspect.return_value = DesktopCatalog(
            Preferences("QWEN", "en", 1., True, "fixed", 128), ("thinking",), 256, True, True, False,
            DesktopSupport(("linux",), ("short_js",)))
        channel.connect.return_value = peer
        status = {}
        backend = X11Backend(owner, APPROVED, choice)
        prefix = "client.platform.linux.backend."
        with (patch(prefix + "Link", Link), patch(prefix + "XTest", Keys),
              patch(prefix + "ScreenReader") as reader):
            reader.return_value.read.side_effect = PermissionError("private target identity")
            with self.assertRaisesRegex(ConnectionError, "video") as error:
                async with asyncio.timeout(4):
                    await run_headless(APPROVED, backend, channel, selection=choice,
                                       callbacks=SessionCallbacks(status=status.update))
            self.assertEqual(status["end_reason"], "video")
            self.assertTrue(owner.stopped.is_set() and peer.closed)
            reader.return_value.close.assert_called_once()
            self.assertFalse(getattr(error.exception, "__notes__", ()))
            self.assertNotIn("private", str(error.exception))
            self.assertNotIn("private", str(status))

    async def test_virtual_audio_expiry_and_epoch(self):
        fake = NS(_last=0, _period=0, _stamp=0, channel=object())
        block = bytes(PCM_SIZE)
        def datagram(slot, ns):
            return PCM_HEADER.pack(slot, ns) + block
        loop = asyncio.get_running_loop()
        with patch.object(loop, "sock_recv", AsyncMock()) as receive:
            async def read(*args):
                if receive.await_count == 1:
                    return datagram(1, 1)
                return datagram(2, perf_counter_ns())
            receive.side_effect = read
            source = VirtualAudio.samples(fake, Event())
            stamp, pcm = await anext(source)
            self.assertEqual((pcm.seq, pcm), (2, block))
            self.assertGreater(stamp, 1)
            VirtualAudio.mute(fake)
            with self.assertRaises(StopAsyncIteration):
                await anext(source)

    async def test_latest_only_source_and_strict_capture_reference(self):
        owner = Owner()
        image = bytes(512 * 384 * 4)
        source = Capture(APPROVED, owner, NS(read=lambda: image), 120)
        frames = source.frames(APPROVED)
        try:
            async with asyncio.timeout(3):
                first, _ = await anext(frames)
                await until(lambda: source.dropped >= 2)
                last, _ = await anext(frames)
                self.assertGreater(last.seq, first.seq + 1)
                self.assertEqual(source.rect_for(last), TARGET.rect)
                self.assertIsNone(source.rect_for(replace(last, capture_id="other")))
        finally:
            source.stop()
            await frames.aclose()
            self.assertTrue(source.join(1))

    @skipUnless(find_spec("av"), "requires PyAV")
    async def test_grant_to_h264_typed_edges_receipt_and_owner_stop(self):
        with patch("client.platform.linux.backend.Link", Link):
            await self.roundtrip()

    async def roundtrip(self):
        choice = selection(CONFIG, TARGET, "QWEN")
        owner, peer = Owner(), Connection()
        channel = AsyncMock(pin_preflight=True)
        channel.inspect.return_value = DesktopCatalog(
            Preferences("QWEN", "en", 1., True, "fixed", 128), ("thinking",), 256, True, True, False,
            DesktopSupport(("linux",), ("short_js",)))
        channel.connect.return_value = peer
        fake = Keys(Link(owner))
        source = Mock()
        source.read.return_value = b"\x10\x34\x70\xff" * (512 * 384)
        backend = X11Backend(owner, APPROVED, choice)
        with patch("client.platform.linux.backend.XTest", return_value=fake), \
                patch("client.platform.linux.backend.ScreenReader", return_value=source):
            task = asyncio.create_task(run_headless(APPROVED, backend, channel, selection=choice))
            try:
                async with asyncio.timeout(5):
                    frame_task = asyncio.create_task(peer.peer.video.get())
                    done, _ = await asyncio.wait((frame_task, task), return_when=asyncio.FIRST_COMPLETED)
                    if task in done:
                        frame_task.cancel()
                        await task
                        self.fail("missing video")
                    packet = await frame_task
                    self.assertTrue(packet.data)
                    basis = Basis("request", 0, packet.frame)
                    peer.commands.send(Action("op/1", 0, basis, "type", '{"text":"a"}', "begin"))
                    peer.commands.send(Action("op/1", 0, basis, "type", "{}", "commit", 1))
                    await until(lambda: any(isinstance(x, Receipt) for x in peer.reports))
                    result, = [x for x in peer.reports if isinstance(x, Receipt)]
                    self.assertEqual(result.status, "completed")
                    owner.revoke()
                    await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(fake.events, [(2, 38), (3, 38)])
        channel.close.assert_awaited_once()
        source.close.assert_called_once()

    @requires_rtc
    async def test_configured_native_adapter_through_real_rtc_and_server_decode(self):
        await self.exchange()

    @requires_rtc
    async def test_authorized_pcm_awaits_ready_then_delivers_opus_alongside_video(self):
        from client.media.av import PcmBlock

        async def samples(stopped):
            slot = 0
            while not stopped.is_set():
                slot += 1
                yield perf_counter_ns(), PcmBlock(b"\x00\x10" * 960, slot)
                await asyncio.sleep(.02)

        audio = Mock(samples=Mock(side_effect=samples))
        await self.exchange(audio)
        audio.samples.assert_called_once()
        audio.mute.assert_called()

    @requires_rtc
    async def test_view_only_reaches_video_without_opening_xtest(self):
        await self.exchange(allow_input=False)

    @requires_rtc
    async def test_explicit_source_transport_through_real_rtc(self):
        await self.exchange(transport="source")

    async def exchange(self, audio=None, *, allow_input=True, transport=None):
        from .linux_rtc import connected

        owner = Owner()
        config = CONFIG if transport is None else {"client": dict(CONFIG["client"], transport=transport)}
        choice = selection(config, TARGET, "QWEN")
        grant = replace(APPROVED, audio=audio is not None, input=allow_input)
        backend = X11Backend(owner, grant, choice, audio=audio)
        fake = Keys(Link(owner))
        source = Mock()
        source.read.return_value = bytes([50, 80, 130, 255]) * (512 * 384)

        with patch("client.platform.linux.backend.Link", Link), \
                patch("client.platform.linux.backend.XTest", return_value=fake) as xtest, \
                patch("client.platform.linux.backend.ScreenReader", return_value=source):
            async with connected(self, config, owner, grant, choice, backend) as (link, receiver):
                self.assertEqual(receiver.decode.transport, transport or "canvas")
                videos = receiver.video()
                video = await anext(videos)
                result = await receiver.decode(video)
                self.assertEqual(result.seq, video.frame.seq)
                if audio is not None:
                    audio.samples.assert_not_called()
                    await link.dispatch(MediaStatus(grant.scope, "asr", "ready", 0))
                    samples = receiver.audio()
                    try:
                        chunk = await anext(samples)
                        self.assertEqual((chunk.scope, len(chunk.data)), (grant.scope, 640))
                        self.assertTrue(any(chunk.data))
                        self.assertEqual(receiver.audio_errors, 0)
                        video = await anext(videos)
                        self.assertGreater(video.frame.seq, result.seq)
                    finally:
                        await samples.aclose()
                if allow_input:
                    basis = Basis("request", 0, video.frame)
                    await link.dispatch(Action("op/1", 0, basis, "keydown", '{"chords":[["Left"]]}'))
                    async for event in link.events():
                        if isinstance(event, Receipt):
                            self.assertEqual(event.status, "completed")
                            break
                    else:
                        self.fail("missing input result")
                else:
                    xtest.assert_not_called()
        self.assertEqual(fake.events, [(2, 113), (3, 113)] if allow_input else [])
        source.close.assert_called_once()
