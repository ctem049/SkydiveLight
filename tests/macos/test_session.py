"""Mac grant, frame and protocol boundaries without personal devices or services."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.app._display import Mark, Picture
from client.app.approval import Pending
from client.app.macos.choices import restore_preferences
from client.app.macos.session import MacController, MacSessionView, project_picture
from client.platform.macos.geometry import FrameMaps, Surface, Target
from client.platform.macos.session import MacBackend
from client.platform.target import TargetIdentity
from client.session.offer import desktop_offer
from deployment.examples.macos_demo import LocalStop, NATIVE, Recorder
from deployment.macos.connection import ConnectionManager
from shared.events import Action, Basis, FollowingAction, FrameRef, Grant, MediaStatus, MotionReceipt, Receipt, Scope
from shared.protocol.desktop import DesktopCatalog, DesktopSupport, DesktopOffer
from shared.protocol.preferences import Preferences
from tests.rtc.credentials import contexts
from transport import RtcConfig, listen
from transport.signaling import TASK_ALPN


SCOPE = Scope("mac-session", 1)
DISPLAY = Surface(2, 0, NATIVE, 2, display_id="test-monitor")
TARGET = Target("display", (DISPLAY,))
PREFS = Preferences("QWEN", "zh", 1., True, "1/1", 128)
CATALOG = DesktopCatalog(PREFS, ("language", "compaction", "scale", "thinking"),
                         256, False, True, True, DesktopSupport(("macos",), ("short_js",)),
                         thresholds=(65536, 32768), suggested_thinking=(145,))
LIBRARY = os.getenv("SKYDIVELIGHT_RTC_LIBRARY")


def config(**client):
    return dict(client=dict(platform="macos", allow_overlay=True, action_protocol="short_js", **client),
                network={"host": "127.0.0.1", "port": 7443, "server_name": "localhost"})


def begin(controller, manager, catalog=CATALOG, protocol="short_js", **changes):
    values = dict(target=TARGET, route=None, protocol=protocol, preferences=catalog.defaults,
                  microphone=None, input=True, overlay=False, paste=False,
                  attach=Mock(), show=Mock())
    return controller.begin(manager, catalog, **(values | changes))


class Projection(unittest.TestCase):
    def test_captions_and_ink_stay_on_real_surfaces(self):
        top = Surface(3, 0, (0, -180, 320, 0), 1)
        mapping = FrameMaps(Target("desktop", (DISPLAY, top)), capacity=1)
        identity = TargetIdentity(mapping.scope)
        frame = FrameRef(SCOPE, 1, "original", 1, 640, 360)
        mapping.remember(frame)
        mark = Mark("arrow", ((10, 190), (50, 275)), "#50f5be", "", (640, 360), 99, uid=1, frame=frame)
        other = replace(mark, points=((350, 15), (410, 150)), uid=2)
        gap = replace(mark, points=((10, 5), (50, 75)), uid=3)
        cross = replace(mark, points=((10, 190), (410, 150)), uid=4)
        picture = Picture(("caption",), (mark, other, gap, cross))
        a, b = project_picture(mapping, picture)
        self.assertEqual((a.captions, b.captions), (("caption",), ()))
        self.assertEqual([m.uid for m in a.marks+b.marks], [1, 2])
        self.assertEqual(a.marks[0].points, ((10, 10), (50, 95)))
        self.assertEqual(b.marks[0].points, ((30, 15), (90, 150)))
        mapping.remember(replace(frame, seq=2))
        self.assertFalse(any(p.marks for p in project_picture(mapping, picture)))
        mapping.invalidate()
        self.assertEqual(project_picture(mapping, picture), (Picture(), Picture()))
        with self.assertRaises(PermissionError):
            identity.check()

    def test_retina_point_is_identical_for_annotation_and_click(self):
        mapping = FrameMaps(TARGET)
        ref = FrameRef(SCOPE, 1, "retina", 1, 640, 360)
        mapping.remember(ref)
        mark = Mark("label", ((201, 121),), "#50f5be", "here", (640, 360), 99, uid=1, frame=ref)
        layer, = project_picture(mapping, Picture(marks=(mark,)))
        self.assertEqual(layer.marks[0].points, ((100, 60),))
        self.assertEqual(mapping.binding(ref).point(201, 121), (-220, 60))

    def test_saved_stream_flag_cannot_disable_or_invent_capability(self):
        for value in (True, False):
            cat = replace(CATALOG, defaults=replace(PREFS, stream_type=value),
                          editable=CATALOG.editable+("stream_type",))
            saved = dict(settings=dict(stream_type=not value, compaction=32768, hz=2.25, thinking=900))
            self.assertEqual(restore_preferences(cat, saved),
                             replace(cat.defaults, compaction=32768))


class Grants(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = ConnectionManager(config())
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.controller = MacController(asyncio.get_running_loop(), self.directory)
        self.addCleanup(self.controller.close)
        self.enterContext(patch.object(Target, "validate"))
        self.manager.start = AsyncMock()

    async def test_authority_follows_picker_and_overlay_failure_does_not_grant_overlay(self):
        show = Mock()
        view = begin(self.controller, self.manager, overlay=True, attach=Mock(side_effect=OSError), show=show)
        self.assertIsInstance(view, MacSessionView)
        self.assertFalse(view.grant.overlay)
        show.assert_called_once_with(view, True)
        async with asyncio.timeout(2):
            while not view.snapshot().done:
                await asyncio.sleep(.005)
        self.manager.start.assert_awaited_once()
        self.assertIs(self.manager.start.await_args.kwargs["mapping"], view.mapping)
        self.controller.retire(view)
        with self.assertRaises(PermissionError):
            begin(self.controller, ConnectionManager(config(target="window")))
        self.assertEqual(begin(self.controller, self.manager, replace(CATALOG, input=False)), Pending.BLOCKED)
        no_stream = replace(CATALOG, defaults=replace(PREFS, stream_type=False))
        self.assertEqual(begin(self.controller, self.manager, no_stream), Pending.BLOCKED)

    async def test_alpn_does_not_resubmit_or_expand_grant(self):
        opts = self.manager.policy.select("short_js", local=self.manager.local)
        backend = MacBackend(TARGET, "short_js")
        grant = Grant(SCOPE, True, False, True, False)
        offer = desktop_offer(grant, backend.layout(), opts, profile=backend.describe(opts), preferences=PREFS)
        self.assertIs(type(offer), DesktopOffer)
        channel = AsyncMock()
        with patch.object(self.manager, "open_channel", return_value=channel) as factory:
            selected = self.manager.channel(("route", None))
            factory.assert_called_once_with(("route", None), pin=True)
        link = await selected.connect(offer)
        channel.connect.assert_awaited_once_with(offer)
        receipt = MotionReceipt(SCOPE, "op/1", 0, "completed", 25, total=1, confirmed=1, uncertain=0,
                                members=("done",))
        await link.report(receipt)
        actual, = channel.connect.return_value.report.await_args.args
        self.assertEqual(actual, receipt)
        self.assertIsInstance(actual, MotionReceipt)
        channel.connect.side_effect = ConnectionError
        with self.assertRaises(ConnectionError):
            await selected.connect(offer)
        channel.connect.assert_awaited_with(offer)
        self.assertEqual(channel.connect.await_count, 2)


class SyntheticCapture:
    """The native boundary supplies blank BGRA frames and zero-filled PCM blocks."""
    skydivelight_clock = staticmethod(perf_counter_ns)

    def __init__(self):
        self.opened = []
        self.closed = []

    def skydivelight_video(self, *args):
        return 1

    def skydivelight_audio(self, uid):
        self.opened.append(uid)
        self.seq = self.previous = 0
        return 2

    def skydivelight_read_at(self, handle, buf, size, stamp):
        stamp._obj.value = perf_counter_ns()
        if handle == 2:
            if stamp._obj.value - self.previous < 20_000_000:
                return 0
            self.previous = stamp._obj.value
            self.seq += 1
            return self.seq
        return 1

    def skydivelight_close(self, handle):
        self.closed.append(handle)


@unittest.skipUnless(LIBRARY and find_spec("av") and find_spec("cryptography"),
                     "set SKYDIVELIGHT_RTC_LIBRARY for the mTLS and WebRTC test")
class Loopback(unittest.IsolatedAsyncioTestCase):
    async def test_microphone_ready_mute_and_resume(self):
        async with asyncio.timeout(15):
            await self.run_peer(TASK_ALPN, "short_js", "QWEN", microphone=("mic-1", "Test"))

    async def check_audio(self, peer, view, api, video, frame):
        self.assertFalse(api.opened)
        await peer.dispatch(MediaStatus(view.grant.scope, "asr", "ready", 0))
        audio = peer.audio()
        first, second = await anext(audio), await anext(audio)
        self.assertLess(first.captured_ns, second.captured_ns)
        self.assertEqual((first.epoch, second.epoch), (0, 0))
        self.assertEqual(api.opened, [b"mic-1"])
        view.control.send("toggle_audio")
        while view.snapshot().audio != "off":
            await asyncio.sleep(.01)
        self.assertEqual(api.closed, [2])
        self.assertGreater((await anext(video)).frame.seq, frame.seq)
        view.control.send("toggle_audio")
        while view.snapshot().audio != "starting":
            await asyncio.sleep(.01)
        self.assertEqual(api.opened, [b"mic-1"])
        await peer.dispatch(MediaStatus(view.grant.scope, "asr", "ready", 2))
        while (resumed := await anext(audio)).epoch == 0:
            pass
        self.assertEqual(resumed.epoch, 2)
        self.assertGreater(resumed.captured_ns, second.captured_ns)
        self.assertEqual(api.opened, [b"mic-1", b"mic-1"])

    async def test_current_peer_both_models(self):
        for alpn, protocol, model in ((TASK_ALPN, "short_js", "QWEN"),
                                      (TASK_ALPN, "short_js", "DEEPSEEK")):
            with self.subTest(alpn=alpn, protocol=protocol, model=model):
                async with asyncio.timeout(15):
                    await self.run_peer(alpn, protocol, model)

    async def run_peer(self, alpn, protocol, model, microphone=None):
        _, tls, identity, folder = contexts(self)
        tls.set_alpn_protocols([alpn])
        prefs = replace(PREFS, model=model)
        server = replace(CATALOG, defaults=prefs, audio=bool(microphone))
        probes = []

        async def inspect(cert):
            self.assertEqual(cert, identity)
            probes.append(cert)
            return server

        rtc = dict(library=LIBRARY, bind_address="127.0.0.1", timeout=5, media_reports=True)
        listener = await listen(host="127.0.0.1", port=0, tls=tls, config=RtcConfig(**rtc),
                                inspect=inspect, authorize=lambda cert, offer: cert == identity)
        self.addAsyncCleanup(listener.close)
        cfg = config(expected_model=model, transport="source")
        cfg["network"].update(port=listener.port, ca=str(folder/"ca.pem"),
                              certificate=str(folder/"client"), key=str(folder/"client"))
        manager = ConnectionManager(dict(cfg, rtc=rtc, encoder=dict(video_codec="libx264", fps=12)))
        with self.assertRaisesRegex(ValueError, "short_js"):
            await manager.inspect(None, "legacy")
        self.assertFalse(probes)
        cat = await manager.inspect(None, protocol)
        self.assertEqual(bool(cat.thresholds), alpn == TASK_ALPN)
        self.assertEqual(bool(cat.suggested_thinking), alpn == TASK_ALPN)
        self.assertTrue(manager.checked_peer)
        controller = MacController(asyncio.get_running_loop(), folder)
        recorder = Recorder()
        api = SyntheticCapture()
        with patch.object(Target, "validate"), patch("client.platform.macos.session.check_access"), \
                patch("client.platform.macos.capture.native", return_value=api), \
                patch("client.platform.macos.session.native") as permissions, \
                patch("client.platform.macos.session.microphones", return_value=(microphone,)), \
                patch("client.platform.macos.session.MacDevice", return_value=recorder), \
                patch("client.platform.macos.session.Controls", side_effect=lambda emit, **kw: LocalStop(emit)):
            permissions.return_value.skydivelight_audio_permission.return_value = 1
            view = begin(controller, manager, cat, protocol, microphone=microphone)
            self.assertIsInstance(view, MacSessionView)
            try:
                offer, peer = await listener.accept()
                self.addAsyncCleanup(peer.close)
                self.assertEqual(offer.grant, view.grant)
                self.assertEqual(offer.device_profile.dialect, protocol)
                self.assertEqual(len(probes), 2)
                self.assertIsNone(manager.checked_peer)
                video = peer.video()
                frame = (await anext(video)).frame
                basis = Basis("test", 0, frame)
                await peer.dispatch(Action("op/1", 0, basis, "mousemove", '{"x":200,"y":120}'))
                await peer.dispatch(FollowingAction("op/2", 0, basis, "mousemove", '{"x":220,"y":140}',
                                                    after="op/1", same_clock=False))
                commands = 2
                results = []
                async for event in peer.events():
                    if isinstance(event, Receipt):
                        results.append((event.action_id, event.status))
                        if len(results) == commands:
                            break
                self.assertEqual(results, [(f"op/{i+1}", "completed") for i in range(commands)])
                self.assertEqual(recorder.position, (-210, 70))
                if microphone:
                    await self.check_audio(peer, view, api, video, frame)
            finally:
                view.stop()
                async with asyncio.timeout(4):
                    while not view.snapshot().done:
                        await asyncio.sleep(.01)
                controller.retire(view)
                controller.close()
                await listener.close()
            self.assertFalse(view.snapshot().error)
            self.assertFalse(view.mapping.scope())
            self.assertEqual(api.closed.count(2), 2 if microphone else 0)
