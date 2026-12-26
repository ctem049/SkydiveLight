"""Two synthetic inference processes with real CLI, codec, mTLS and WebRTC."""
import asyncio
from importlib.util import find_spec
import os
import unittest
from pathlib import Path


from client.media.av import AvEncoder, PcmBlock
from client.session.offer import desktop_offer
from deployment.server import permits, serve_peer, server_options
from transport import RtcConfig, connect, listen
from inference.models import Model
from server.runtime.audio import DecodedPCM
from server.speech.asr import SocketRecognizer
from shared.events import ActionProgress, Receipt
from tests.integration.test_resident_cli import resident, wait_for
from tests.integration.test_windows_media import pattern
from tests.integration.test_windows_session import BOUNDS, OPTIONS, Rig
from tests.rtc.credentials import contexts
from tests.server.fakes import GRANT, SCOPE
from tests.server.test_asr import Service


def settings(model):
    return server_options(dict(
        server=dict(model=model.name, scale="1/2", video_timeout=15),
        observation=dict(hz=10), cli=dict(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15),
        foreground=dict(socket="unused", lease="synthetic", version="test", rank=0),
    ))


class Deployment(unittest.TestCase):
    def test_synthetic_audio_keeps_sample_ticks_across_delayed_sends(self):
        from tests.integration.desktop_fixture import audio_block

        first, pcm = audio_block(b"xy", 123, 0)
        next_slot, quiet = audio_block(b"xy", 123, 1)
        self.assertEqual((next_slot - first, pcm.seq, quiet.seq), (20_000_000, 1, 2))
        self.assertEqual((len(pcm), pcm[:2], quiet), (1920, b"xy", bytes(1920)))

    def test_group_diagnostic_never_includes_error_text_or_absolute_path(self):
        from deployment.server import failure_sites

        try:
            raise ValueError("sensitive payload")
        except ValueError as cause:
            group = ExceptionGroup("private", [ExceptionGroup("nested", [cause]), TimeoutError()])
        first, second = failure_sites(group)
        self.assertTrue(first.startswith("ValueError@test_rtc_desktop.py:"))
        self.assertNotIn("sensitive", first)
        self.assertNotIn(str(Path(__file__).parent), first)
        self.assertEqual(second, "TimeoutError")

    def test_fixture_negotiates_language_and_target_without_downgrade(self):
        from shared.protocol.desktop import DesktopOffer
        from tests.integration.desktop_fixture import fixture_offer

        for window in (True, False):
            with self.assertRaises(ValueError):
                fixture_offer(GRANT, BOUNDS, {"client": {"action_protocol": "legacy"}}, window)
            options, offer = fixture_offer(GRANT, BOUNDS, {"client": {}}, window)
            self.assertEqual(offer.transport, "source")
            self.assertEqual(offer.monitors, (BOUNDS,))
            self.assertTrue(options.timeline)
            self.assertIs(type(offer), DesktopOffer)
            self.assertEqual(offer.profile.dialect, "short_js")
            self.assertEqual(offer.profile.timeline, options.timeline)
            self.assertEqual(offer.profile.target, "window" if window else "desktop")

    def test_success_must_belong_to_the_click_that_hit_the_target(self):
        from tests.integration.desktop_fixture import Recorder
        from shared.events import Action, Basis, Scope
        from tests.server.fakes import frame
        device = Recorder(BOUNDS)
        action = Action("tap", 0, Basis("req", 0, frame(10)), "click", "{}")
        device.bind_observe(None, lambda: action)
        device.move(BOUNDS[0] + 160, BOUNDS[1] + 300)
        device.down(1)
        self.assertEqual(device.hits, {(SCOPE, 0, "tap")})
        for key, gen, status in (("other", 0, "completed"), ("tap", 1, "completed"),
                                 ("tap", 0, "unknown"), ("tap", 0, "partial")):
            r = Receipt(SCOPE, key, gen, status, 10)
            self.assertFalse(device.confirmed([r]))
        done = Receipt(SCOPE, "tap", 0, "completed", 11)
        self.assertEqual(device.confirmed([done]), ["tap"])
        self.assertFalse(device.confirmed([Receipt(Scope("other", 1), "tap", 0, "completed", 11)]))

    def test_cross_host_diagnostic_requires_an_actual_target_click(self):
        from tests.integration.desktop_fixture import clicked_folder

        move = ("move", BOUNDS[0] + 200, BOUNDS[1] + 300)
        self.assertFalse(clicked_folder([move], BOUNDS))
        self.assertFalse(clicked_folder([move, ("move", -500, 100), ("down", 1)], BOUNDS))
        self.assertFalse(clicked_folder([move, ("down", 3)], BOUNDS))
        self.assertTrue(clicked_folder([move, ("down", 1)], BOUNDS))

    def test_certificate_and_requested_rights_must_both_be_allowed(self):
        from shared.protocol.desktop import DesktopProfile
        offer = desktop_offer(GRANT, (BOUNDS,), OPTIONS, voice_receipts=True,
                              profile=DesktopProfile("windows", "desktop", "short_js"))
        app = dict(allow_input=True, allow_overlay=True, asr_socket="/local/asr")
        self.assertTrue(permits(app, {b"client"}, b"client", offer))
        self.assertFalse(permits(app, {b"other"}, b"client", offer))
        for right in app:
            reduced = {k: v for k, v in app.items() if k != right}
            self.assertFalse(permits(reduced, {b"client"}, b"client", offer))

    def test_desktop_cannot_hide_authorization_scope(self):
        from deployment.client import launch
        from unittest.mock import patch
        with patch("deployment.client.transport", return_value={}), patch("client.app.run_panel") as panel:
            for overrides, language, scope in (({}, "en", "All displays"),
                                               ({"language": "zh"}, "zh", "全部显示器")):
                launch(dict(network=dict(server_name="local"),
                            client=dict(target="desktop", label="Only window", **overrides)))
                self.assertEqual(panel.call_args.kwargs["language"], language)
                self.assertEqual(panel.call_args.kwargs["target_name"], scope)
                self.assertIsNone(panel.call_args.kwargs["microphone_name"])


@unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX") and os.getenv("SKYDIVELIGHT_RTC_LIBRARY")
                     and find_spec("av") and find_spec("cryptography"), "optional CLI and RTC")
class LiveRTC(unittest.IsolatedAsyncioTestCase):
    async def test_same_wire_and_streaming_for_both_models(self):
        for model in Model:
            with self.subTest(model=model):
                async with asyncio.timeout(35):
                    await self.roundtrip(model)

    async def roundtrip(self, model):
        config = RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1")
        client_tls, server_tls, identity, _ = contexts(self)
        from shared.protocol.desktop import DesktopProfile
        offer = desktop_offer(GRANT, (BOUNDS,), OPTIONS, voice_receipts=True,
                              profile=DesktopProfile("windows", "desktop", "short_js"))
        listener = await listen(host="127.0.0.1", port=0, tls=server_tls, config=config,
                                authorize=lambda der, item: der == identity and item == offer)
        self.addAsyncCleanup(listener.close)
        sender = await connect(offer, host="127.0.0.1", port=listener.port, server_hostname="localhost",
                               tls=client_tls, config=config)
        self.addAsyncCleanup(sender.close)
        accepted, receiver = await listener.accept()
        statuses, receipts = {}, []
        rig = Rig(encoder=AvEncoder(), progress=True, status=statuses.update, wait_for_asr=True)
        rig.link = sender
        report = sender.report

        async def record(item):
            await report(item)
            receipts.append(item)

        def respond(service, message):
            if message["op"] == "start":
                service.send("ready")
            elif message["op"] == "audio" and message["seq"] == 1:
                service.send("speech_start", seq=1)
                service.send("partial", text="new input", seq=1, voice=1, rev=1)

        sender.report = record
        service = Service(respond)
        speech = DecodedPCM(SocketRecognizer(SCOPE, connect=service.connect))
        async with resident(model, "stream") as (target, connector, gate):
            args = settings(model)
            args["foreground"] = target
            await rig.start()
            try:
                async with asyncio.TaskGroup() as jobs:
                    async def serve():
                        await serve_peer(accepted, receiver, speech=speech, connector=connector, **args)
                    job = jobs.create_task(serve())
                    rig.source.post(10, pattern())
                    await wait_for(lambda: statuses.get("observed") == 1 and rig.source.audio_runs)
                    for seq in (1, 2):
                        rig.source.sound.send((rig.session.clock() + seq * 20_000_000,
                                               PcmBlock(b"\x01\x10" * 960, seq)))
                    await wait_for(lambda: service.audio and service.audio[0])
                    await asyncio.sleep(.08)
                    rig.source.post(11, pattern())
                    await wait_for(lambda: ("text", "你") in rig.device.events)
                    await wait_for(lambda: any(isinstance(r, Receipt) for r in receipts)
                                   and statuses.get("observed") == 2)
                    self.assertEqual(sum(isinstance(r, Receipt) for r in receipts), 1)
                    self.assertEqual(statuses["observed"], 2)
                    gate.write(b"finish\n")
                    await gate.drain()
                    await wait_for(lambda: sum(isinstance(r, Receipt) for r in receipts) == 2)
                    self.assertEqual(rig.device.events[-1], ("text", "好"))
                    ids = [r.action_id for r in receipts if isinstance(r, Receipt)]
                    self.assertEqual(len(set(ids)), 2)
                    for uid in ids:
                        stages = [r.stage if isinstance(r, ActionProgress) else r.status
                                  for r in receipts
                                  if isinstance(r, (ActionProgress, Receipt)) and r.action_id == uid]
                        self.assertEqual(stages, ["queued", "running", "completed"])
                    self.assertEqual([r.status for r in receipts if isinstance(r, Receipt)],
                                     ["completed"] * 2)
                    self.assertEqual((await rig.acks.get()).frame_seq, 11)
                    await rig.end()
                    await job
            finally:
                rig.session.revoke()
                await asyncio.gather(rig.job, return_exceptions=True)
