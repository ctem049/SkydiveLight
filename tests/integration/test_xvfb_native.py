"""Opt-in, CPU-only Linux tests. Create a private Xvfb, never use inherited DISPLAY."""
import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import secrets
import select
import shutil
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

from client.platform.linux.backend import X11Backend
from client.platform.linux.capture import PCM_HEADER, PCM_SIZE, VirtualAudio
from client.platform.linux.input import Device, XTest
from client.platform.linux.owner import Allocation, Controls, Target
from client.platform.linux.x11 import Link, ScreenReader
from client.session.headless import run_headless
from deployment.x11 import selection
from shared.events import Action, Basis, MediaStatus, Receipt
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from tests.server.fakes import GRANT
from tests.server.test_live import until
from .test_windows_session import Connection


@contextmanager
def private_display(*extra):
    # Pass only a new authorization file to our own server. No xhost changes.
    with TemporaryDirectory() as folder:
        auth = Path(folder, "authority")
        fields = (b"", b"", b"MIT-MAGIC-COOKIE-1", secrets.token_bytes(16))
        auth.write_bytes(b"\xff\xff" + b"".join(struct.pack("!H", len(x)) + x for x in fields))
        auth.chmod(0o600)
        rd, wr = os.pipe()
        proc = None
        try:
            proc = subprocess.Popen(
                ["Xvfb", "-displayfd", str(wr), "-screen", "0", "512x384x24",
                 "-nolisten", "tcp", "-auth", str(auth), "-noreset", *extra],
                pass_fds=(wr,), stdin=subprocess.DEVNULL)
            os.close(wr)
            wr = None
            if not select.select([rd], [], [], 6)[0]:
                raise TimeoutError("private Xvfb did not open")
            number = os.read(rd, 32).strip()
            if not number.isdigit() or proc.poll() is not None:
                raise RuntimeError("missing Xvfb allocation")
            target = Target(":" + number.decode("ascii"), 512, 384)
            with patch.dict(os.environ, {"DISPLAY": "invalid", "XAUTHORITY": str(auth)}):
                yield target, proc.pid
        finally:
            os.close(rd)
            if wr is not None:
                os.close(wr)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _create_window(link, pid):
    if link.server[0] != pid:
        raise PermissionError("only the newly allocated Xvfb may receive test input")
    root = link.root
    wid = link.connection.generate_id()
    # Solid RGB 0x2468ac. Subscribe to key/button events on this window only.
    link.core.CreateWindowChecked(root.depth, wid, root.window, 0, 0, root.width, root.height,
                                  0, 1, root.visual, 2 | 2048, [0x2468ac, 15]).check()
    link.core.MapWindowChecked(wid).check()
    link.core.SetInputFocusChecked(1, wid, 0).check()
    return wid


def events(link, wid):
    result = []
    while (event := link.connection.poll_for_event()) is not None:
        if getattr(event, "event", None) == wid and event.event_number in (2, 3, 4, 5):
            result.append((event.event_number, event.detail))
    return result


@skipUnless(sys.platform == "linux" and os.getenv("SKYDIVE_TEST_XVFB") == "1",
            "requires an explicitly requested private Xvfb")
class Native(IsolatedAsyncioTestCase):
    def allocate(self, *args):
        self.assertTrue(shutil.which("Xvfb") and find_spec("xcffib"), "install Xvfb and xcffib")
        target, pid = self.enterContext(private_display(*args))
        rd, wr = os.pipe()
        self.addCleanup(os.close, rd)
        self.addCleanup(os.close, wr)
        self.owner = self.enterContext(Allocation(target, rd))
        self.window = Link(self.owner)
        self.addCleanup(self.window.close)
        self.wid = _create_window(self.window, pid)
        return rd, wr

    async def test_server_owner_and_replacement_guards(self):
        rd, wr = self.allocate()
        with self.assertRaises(OSError):
            with Allocation(self.owner.target, rd):
                self.fail("accepted a concurrently held display")
        os.write(wr, b"x")
        await until(self.owner.stopped.is_set)
        with self.assertRaises(PermissionError):
            self.owner.check()

    async def test_server_disappearance_and_owner_eof_are_distinct(self):
        for stop in (True, False):
            with self.subTest(owner_stop=stop), ExitStack() as resources:
                rd, wr = os.pipe()
                resources.callback(os.close, rd)
                seen = []
                with private_display() as (target, _):
                    owner = resources.enter_context(Allocation(target, rd))
                    Controls(owner, seen.append).start()
                    if stop:
                        os.close(wr)
                        await until(lambda: bool(seen))
                    else:
                        resources.callback(os.close, wr)
                await until(lambda: bool(seen))
                self.assertEqual(seen, ["revoke" if stop else "video_failed"])
                self.assertTrue(owner.stopped.is_set())

    async def test_delayed_submission_retains_exclusive_display_until_native_close(self):
        from threading import Event, Thread
        target, pid = self.enterContext(private_display())
        rd, wr = os.pipe()
        self.addCleanup(os.close, rd)
        self.addCleanup(os.close, wr)
        entered, release = Event(), Event()
        with Allocation(target, rd) as owner:
            link = Link(owner)
            self.assertEqual(link.server[0], pid)

            def stall():
                with link.io():
                    entered.set()
                    release.wait(6)

            worker = Thread(target=stall, daemon=True)
            worker.start()
            self.assertTrue(entered.wait(1))
            with self.assertRaisesRegex(TimeoutError, "submission did not exit"):
                await asyncio.to_thread(link.close)
        try:
            with self.assertRaises(OSError):
                with Allocation(target, rd):
                    self.fail("display reused while native worker still in flight")
        finally:
            release.set()
            worker.join(2)
        await until(lambda: link._guard.fileno() == -1)
        with Allocation(target, rd) as fresh:
            fresh.check()

    async def test_no_extensions_no_input_fallback(self):
        self.allocate("-extension", "XTEST", "-extension", "MIT-SHM")
        reader = ScreenReader(self.window)
        self.addCleanup(reader.close)
        self.assertEqual(reader.mode, "get_image")
        self.assertEqual(reader.read()[:3], b"\xac\x68\x24")
        with self.assertRaises(PermissionError):
            XTest(self.window)

    async def test_root_pixels_and_real_events(self):
        self.allocate()
        for shared in (True, False):
            reader = ScreenReader(self.window, shared=shared)
            try:
                self.assertEqual(reader.mode, "shm" if shared else "get_image")
                self.assertEqual(reader.read()[:3], b"\xac\x68\x24")
                self.window.core.ChangeWindowAttributesChecked(self.wid, 2, [0x735124]).check()
                self.window.core.ClearAreaChecked(False, self.wid, 0, 0, 0, 0).check()
                self.assertEqual(reader.read()[:3], b"\x24\x51\x73")
                self.window.core.ChangeWindowAttributesChecked(self.wid, 2, [0x2468ac]).check()
                self.window.core.ClearAreaChecked(False, self.wid, 0, 0, 0, 0).check()
            finally:
                reader.close()
        api = XTest(self.window)
        d = Device(api)
        d.bind_submit(self.owner.check)
        bounds = (self.owner.target.rect,)
        d.check(bounds, "key")
        d.down("Control_L")
        d.down("Left")
        d.up("Left")
        d.up("Control_L")
        d.check(bounds, "move", (45, 30))
        d.move(45, 30)
        d.down(1)
        d.move(75, 54)
        d.up(1)
        self.assertEqual(d.cursor(), (75, 54))
        down, left = api.mapping[0xffe3][0], api.mapping[0xff51][0]
        self.assertEqual(events(self.window, self.wid),
                         [(2, down), (2, left), (3, left), (3, down), (4, 1), (5, 1)])

    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY"), "requires local WebRTC library")
    async def test_xvfb_through_rtc_with_audio_and_a_held_key(self):
        from .linux_rtc import connected

        self.allocate()
        grant = replace(GRANT, overlay=False, audio=True)
        config = dict(client=dict(platform="linux", target="display"))
        choice = selection(config, self.owner.target, "QWEN")
        origin, sink = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(origin.close)
        self.addCleanup(sink.close)
        origin.setblocking(False)
        backend = X11Backend(self.owner, grant, choice, audio=VirtualAudio(sink))
        code = XTest(self.window).mapping[0xff51][0]

        async def pulses():
            for slot in range(1, 101):
                await asyncio.sleep(.02)
                origin.send(PCM_HEADER.pack(slot, perf_counter_ns()) + b"\x00\x10" * 960)

        async with connected(self, config, self.owner, grant, choice, backend) as (link, receiver):
            videos = receiver.video()
            first = await anext(videos)
            frame = await receiver.decode(first)
            self.assertEqual(frame.seq, first.frame.seq)
            i = 3 * ((frame.height // 2) * frame.width + frame.width // 2)
            for actual, expected in zip(frame.pixels[i:i + 3], (0x24, 0x68, 0xac), strict=True):
                self.assertAlmostEqual(actual, expected, delta=10)
            await link.dispatch(MediaStatus(grant.scope, "asr", "ready", 0))
            samples = receiver.audio()
            producer = asyncio.create_task(pulses())
            try:
                chunk = await anext(samples)
                self.assertEqual((chunk.scope, len(chunk.data)), (grant.scope, 640))
                self.assertTrue(any(chunk.data))
                self.assertEqual(receiver.audio_errors, 0)
                next_video = await anext(videos)
                self.assertGreater(next_video.frame.seq, first.frame.seq)
                basis = Basis("request", 0, next_video.frame)
                await link.dispatch(Action("op/1", 0, basis, "keydown", '{"chords":[["Left"]]}'))
                async for event in link.events():
                    if isinstance(event, Receipt):
                        self.assertEqual((event.action_id, event.status), ("op/1", "completed"))
                        break
                else:
                    self.fail("missing input result")
            finally:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
                await samples.aclose()
        self.assertEqual(events(self.window, self.wid), [(2, code), (3, code)])

    async def test_js_headless_without_timeline(self):
        await self.roundtrip(timeline=False, audio=False)

    async def test_js_headless_and_virtual_opus(self):
        await self.roundtrip(timeline=True, audio=True)

    async def roundtrip(self, *, timeline, audio):
        self.assertTrue(find_spec("av"), "requires PyAV")
        _, wr = self.allocate()
        grant = replace(GRANT, overlay=False, audio=audio)
        config = dict(client=dict(platform="linux", target="display"), input=dict(timeline=timeline))
        choice = selection(config, self.owner.target, "QWEN")
        self.assertEqual(choice.profile.timeline, timeline)
        channel = AsyncMock(pin_preflight=True)
        channel.inspect.return_value = DesktopCatalog(
            Preferences("QWEN", "en", 1., True, "fixed", 128), ("thinking",), 256, True, True, False,
            DesktopSupport(("linux",), ("short_js",)))
        peer = Connection()
        channel.connect.return_value = peer
        pcm = None
        if audio:
            origin, sink = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.addCleanup(origin.close)
            self.addCleanup(sink.close)
            pcm = VirtualAudio(sink)
        backend = X11Backend(self.owner, grant, choice, audio=pcm)
        task = asyncio.create_task(run_headless(grant, backend, channel, selection=choice))
        try:
            async with asyncio.timeout(8):
                video = await peer.peer.video.get()
                self.assertTrue(video.data)
                if audio:
                    peer.commands.send(MediaStatus(grant.scope, "asr", "ready", 0))
                    for i in range(1, 6):
                        await asyncio.sleep(.02)
                        origin.send(PCM_HEADER.pack(i, perf_counter_ns()) + bytes(PCM_SIZE))
                    self.assertTrue((await peer.peer.audio.get()).data)
                basis = Basis("request", 0, video.frame)
                peer.commands.send(Action("op/1", 0, basis, "type", '{"text":"a"}', "begin"))
                peer.commands.send(Action("op/1", 0, basis, "type", "{}", "commit", 1))
                peer.commands.send(Action("op/2", 0, basis, "keydown", '{"chords":[["Left"]]}'))
                await until(lambda: sum(isinstance(r, Receipt) for r in peer.reports) == 2)
                self.assertEqual([r.status for r in peer.reports if isinstance(r, Receipt)],
                                 ["completed", "completed"])
                os.write(wr, b"x")
                await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        letters = events(self.window, self.wid)
        self.assertEqual([e for e, _ in letters], [2, 3, 2, 3])
        self.assertEqual(letters[2][1], letters[3][1])
        channel.close.assert_awaited_once()
