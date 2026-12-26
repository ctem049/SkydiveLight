import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
import random
import ssl
import sys
import unittest

from client.media.av import AvEncoder, BgraFrame
from transport import RtcConfig, connect, listen
from transport.link import Client, Peer
from shared.events import (
    Action, ActionProgress, AnnotationState, AudioBoundary, Basis, Control, FrameRef, Grant,
    MediaStatus, Overlay, Receipt, Scope, SpeechAck, VideoGap,
)
from shared.protocol.desktop import DesktopOffer
from tests.rtc.credentials import contexts

LIBRARY = os.getenv("SKYDIVELIGHT_RTC_LIBRARY")
SCOPE = Scope("rtc-test", 3)
GRANT = Grant(SCOPE, True, True, True, True)
OFFER = DesktopOffer(GRANT, ((0, 0, 320, 180),), True, True, True, True, True, True, True, True)
FRAME = FrameRef(SCOPE, 1, "capture-1", 1, 320, 180)


async def source(values):
    for item in values:
        yield item


class Feedback(unittest.TestCase):
    def test_only_exact_sent_frame_is_timed(self):
        from collections import OrderedDict
        from unittest.mock import Mock, patch

        ack = Mock(spec=MediaStatus, source="video", status="ready", seq=1, frame_seq=220)

        client = object.__new__(Client)
        client._decoded = client._ready_roundtrip_ns = None
        client._sent_video = OrderedDict({1: 7, 220: 55})
        with patch.object(Peer, "_receive", return_value=ack), patch(
                "transport.link.perf_counter_ns", return_value=100):
            client._receive("control", None)
        self.assertEqual((client._decoded, client._ready_roundtrip_ns), (1, 45))
        # A newer successful decode supersedes earlier unreported frames.
        self.assertFalse(client._sent_video)
        self.assertIsNone(client._ready_since)


@unittest.skipUnless(LIBRARY and find_spec("cryptography"), "requires isolated libdatachannel and test CA")
class Loopback(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client_tls, server_tls, self.identity, self.folder = contexts(self)
        self.config = RtcConfig(LIBRARY, bind_address="127.0.0.1", timeout=4)
        self.scopes = {SCOPE}
        self.listener = await listen(
            host="127.0.0.1", port=0, tls=server_tls, config=self.config,
            authorize=lambda cert, offer: cert == self.identity and offer.grant.scope in self.scopes,
        )
        self.addAsyncCleanup(self.listener.close)

    async def open(self, offer=OFFER):
        client = await connect(offer, host="127.0.0.1", port=self.listener.port,
                               tls=self.client_tls, config=self.config, server_hostname="localhost")
        self.addAsyncCleanup(client.close)
        accepted, server = await asyncio.wait_for(self.listener.accept(), 2)
        self.assertEqual(offer, accepted)
        self.addAsyncCleanup(server.close)
        return client, server

    @unittest.skipUnless(find_spec("av"), "requires optional PyAV")
    async def test_native_depacketizer_compatibility(self):
        self.listener._config = replace(self.config, reorder_video=False)
        await self.test_media_and_control()

    @unittest.skipUnless(find_spec("av"), "requires optional PyAV")
    async def test_media_and_control(self):
        import av

        client, server = await self.open()
        client._expect_ready = True
        for candidate in client.selected_pair():
            self.assertIn("UDP", candidate)
            self.assertIn("127.0.0.1", candidate)
        encoder = AvEncoder()
        rng = random.Random(12)
        vt = (2**32 - 900) * 10**9 // 90000
        at = (2**32 - 200) * 10**9 // 48000
        frames = [(replace(FRAME, seq=n+1, capture_id=f"capture-{n}", captured_ns=vt+n*35_000_000),
                   BgraFrame(rng.randbytes(320*180*4), (0, 0, 320, 180))) for n in range(3)]
        samples = [(at + i * 20_000_000, bytes(1920)) for i in range(3)]
        video = [v async for v in encoder.video(source(frames))]
        audio = [replace(a, epoch=7) async for a in encoder.audio(SCOPE, source(samples))]
        self.assertGreater(len(video[0].data), 18000)
        vstream, astream = server.video(), server.audio()
        decoder = av.CodecContext.create("h264", "r")
        for v, a in zip(video, audio):
            await asyncio.gather(client.send_video(v), client.send_audio(a))
            rxv, rxa = await asyncio.wait_for(asyncio.gather(anext(vstream), anext(astream)), 2)
            self.assertEqual(rxv.frame, v.frame)
            self.assertEqual(rxa, a)
            image, = decoder.decode(av.Packet(rxv.data))
            self.assertFalse(image.is_corrupt)
            self.assertEqual((image.width, image.height), (320, 180))
        self.assertEqual(server.dropped, {"video": 0, "audio": 0})
        self.assertEqual(client.video_feedback().sent, len(video))
        async with asyncio.timeout(2):
            while any(client.echo.rtt(lane) is None for lane in ("control", "metadata")):
                await asyncio.sleep(.005)
        self.assertGreater(client.video_feedback().control_rtt_ns, 0)
        self.assertGreater(client.video_feedback().media_rtt_ns, 0)
        self.assertIsNone(client.video_feedback().ready)
        count = MediaStatus(SCOPE, "video", "ready", 1)
        await server.dispatch(count)
        self.assertEqual(await asyncio.wait_for(anext(client.commands()), 1), count)
        self.assertEqual(client.video_feedback().ready, 1)
        self.assertIsNone(client.video_feedback().ready_roundtrip_ns)  # count is not a frame ID
        if hasattr(count, "frame_seq"):
            ack = replace(count, seq=2, frame_seq=video[-1].frame.seq)
            await server.dispatch(ack)
            self.assertEqual(await asyncio.wait_for(anext(client.commands()), 1), ack)
            self.assertGreater(client.video_feedback().ready_roundtrip_ns, 0)
        command = Action("id", 4, Basis("request", 3, video[-1].frame), "type", "{}")
        await server.dispatch(command)
        self.assertEqual(await asyncio.wait_for(anext(client.commands()), 1), command)

    async def test_retry_only_before_grant_and_only_transient(self):
        from unittest.mock import AsyncMock, Mock, patch
        from transport.signaling import Connection
        conn = Connection(host="127.0.0.1", port=0, tls=self.client_tls, config=self.config)
        conn._open = AsyncMock(side_effect=[ConnectionResetError(), (1, 2)])
        self.assertEqual(await conn._take(), (1, 2))
        self.assertEqual(conn._open.await_count, 2)
        conn._open = AsyncMock(side_effect=ConnectionRefusedError())
        with self.assertRaises(ConnectionRefusedError):
            await conn._take()
        self.assertEqual(conn._open.await_count, 2)
        conn._open = AsyncMock(side_effect=ssl.SSLCertVerificationError())
        with self.assertRaises(ssl.SSLCertVerificationError):
            await conn._take()
        self.assertEqual(conn._open.await_count, 1)
        writer = Mock(spec=asyncio.StreamWriter)
        writer.get_extra_info.return_value.selected_alpn_protocol.return_value = None
        conn._open = AsyncMock(return_value=(None, writer, None, None))
        with patch("transport.signaling._send", side_effect=ConnectionResetError()) as send, \
                patch("transport.signaling._finish", new_callable=AsyncMock):
            with self.assertRaises(ConnectionResetError):
                await conn.connect(OFFER)
        send.assert_awaited_once()
        self.assertEqual(conn._open.await_count, 1)

    async def test_commands_reports_and_loss(self):
        client, server = await self.open()
        commands, events = client.commands(), server.events()
        messages = [GRANT, AudioBoundary(SCOPE, 2, "paused", 16),
                    ActionProgress(SCOPE, "action", 1, "queued", 13),
                    Receipt(SCOPE, "action", 1, "completed", 14)]
        for message in messages:
            await client.report(message)
        for message in messages:
            self.assertEqual(await asyncio.wait_for(anext(events), 1), message)
        updates = [Overlay(SCOPE, str(i), "caption", "{}", Basis("x", i, FRAME))
                   for i in range(30)]
        for item in updates:
            await server.dispatch(item)
        control = [Control(SCOPE, 1, "pause"), VideoGap(SCOPE, 1),
                   MediaStatus(SCOPE, "video", "ready", 1), SpeechAck(SCOPE, "u", 0, "r", 1, 1, True)]
        for item in control:
            await server.dispatch(item)
        async with asyncio.timeout(2):
            while len(client._messages.control) < len(control):
                await asyncio.sleep(.005)
            for item in control + updates:
                self.assertEqual(await anext(commands), item)
        await server.close()
        self.assertIsNone(await asyncio.wait_for(anext(commands, None), 2))

    async def test_denied_grant_replay_and_foreign_scope(self):
        foreign = replace(OFFER, grant=replace(GRANT, scope=Scope("denied", 1)))
        with self.assertRaises(PermissionError):
            await self.open(foreign)
        client, server = await self.open()
        with self.assertRaises(PermissionError):
            await client.report(replace(GRANT, input=False))
        with self.assertRaises(PermissionError):
            await server.dispatch(Action("x", 1, Basis("r", 0, replace(
                FRAME, scope=foreign.grant.scope)), "click", "{}"))
        await client.close()
        await asyncio.wait_for(server.closed.wait(), 2)
        with self.assertRaises(PermissionError):
            await self.open()
        self.assertGreaterEqual(self.listener.rejected, 2)
        fresh = Scope(SCOPE.session_id, SCOPE.epoch + 1)
        self.scopes.add(fresh)
        await self.open(replace(OFFER, grant=replace(GRANT, scope=fresh)))

    async def test_no_annotation_reports_without_overlay_grant(self):
        offer = replace(OFFER, grant=replace(GRANT, overlay=False), persistent_marks=False)
        client, server = await self.open(offer)
        self.assertFalse(client.annotation_reports)
        with self.assertRaises(PermissionError):
            await client.report(AnnotationState(SCOPE, 1, False))
        await client.close()
        await asyncio.wait_for(server.closed.wait(), 2)

    async def test_independent_authorizations_and_audio_disabled(self):
        other = Scope("other", 1)
        self.scopes.add(other)
        second = replace(OFFER, grant=replace(GRANT, scope=other, audio=False), voice_receipts=False)
        one, first = await self.open()
        two, next_server = await self.open(second)
        self.assertIsNone(await anext(next_server.audio(), None))
        with self.assertRaises(PermissionError):
            await two.report(AudioBoundary(other, 1, "live", 1))
        with self.assertRaises(PermissionError):
            await next_server.dispatch(SpeechAck(other, "x", 0, "r", 0, 0, True))
        await one.close()
        await asyncio.wait_for(first.closed.wait(), 2)
        await two.report(second.grant)
        self.assertEqual(await asyncio.wait_for(anext(next_server.events()), 1), second.grant)

    async def test_no_trust_bypass(self):
        insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure.check_hostname = False
        with self.assertRaises(ValueError):
            await connect(OFFER, host="127.0.0.1", port=self.listener.port, tls=insecure,
                          config=self.config)

    async def test_repeated_grants_retire_native_callbacks_during_concurrent_close(self):
        from transport import _native

        old = set()
        for epoch in range(10, 14):
            scope = replace(SCOPE, epoch=epoch)
            self.scopes.add(scope)
            async with asyncio.timeout(10):
                client, server = await self.open(replace(OFFER, grant=replace(GRANT, scope=scope)))
                peers = (client, server)
                cookies = {p._native.cookie.value for p in peers}
                self.assertEqual(len(cookies), 2)
                self.assertFalse(cookies & old)
                self.assertTrue(cookies <= _native._owners.keys())
                # Model an already queued notification arriving after native teardown.
                for retired in old:
                    _native._post(retired, "closed", 5)
                pause = Control(scope, 1, "pause")
                await server.dispatch(pause)
                self.assertEqual(await anext(client.commands()), pause)
                waiting = asyncio.create_task(anext(server.video(), None))
                await asyncio.sleep(0)
                if epoch % 2:
                    client._control.close()
                await asyncio.gather(client.close(), server.close(), client.close(), server.close())
                self.assertIsNone(await waiting)
                self.assertFalse(cookies & _native._owners.keys())
                for peer in peers:
                    self.assertTrue(peer.closed.is_set())
                    self.assertIsNone(peer._native.pc)
                old.update(cookies)

    async def test_missing_video_does_not_delay_control_or_stop(self):
        client, server = await self.open()
        video = asyncio.create_task(anext(server.video(), None))
        await asyncio.sleep(.02)
        self.assertFalse(video.done())
        gap = VideoGap(SCOPE, 12)
        await server.dispatch(gap)
        self.assertEqual(await asyncio.wait_for(anext(client.commands()), 1), gap)
        self.assertEqual(client.video_feedback().gaps, 1)
        await client.close()
        self.assertIsNone(await asyncio.wait_for(video, 2))

    async def test_saturated_metadata_is_not_control_and_tls_loss_revokes(self):
        client, server = await self.open()
        self.assertEqual(set(server._native.channels), {"metadata", "display"})
        # Simulate the native callback capacity being exhausted before Python can drain.
        before = server._inflight
        server._inflight = 8192
        server._notify("message", server._native.channels["metadata"], b"dropped")
        server._inflight = before
        pause = Control(SCOPE, 1, "pause")
        await server.dispatch(pause)
        self.assertEqual(await asyncio.wait_for(anext(client.commands()), 1), pause)
        await client.report(GRANT)
        self.assertEqual(await asyncio.wait_for(anext(server.events()), 1), GRANT)
        server._control.close()
        await asyncio.wait_for(client.closed.wait(), 2)
        self.assertIsNone(await anext(client.commands(), None))

    async def test_media_disconnect_closes_independent_control(self):
        client, server = await self.open()
        client._notify("closed")
        await asyncio.wait_for(client.closed.wait(), 2)
        self.assertTrue(client._control.is_closing())
        await asyncio.wait_for(server.closed.wait(), 2)
        with self.assertRaises(ConnectionError):
            await server.dispatch(Control(SCOPE, 1, "resume"))

    @unittest.skipUnless(find_spec("av"), "requires optional PyAV")
    async def test_distinct_client_process(self):
        import av

        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-m", "tests.rtc.child", str(self.listener.port), str(self.folder))
        try:
            async with asyncio.timeout(12):
                offer, server = await self.listener.accept()
                self.assertEqual(offer, OFFER)
                video, audio = await asyncio.gather(anext(server.video()), anext(server.audio()))
                self.assertEqual((video.frame, audio.captured_ns), (FRAME, 12))
                pic, = av.CodecContext.create("h264", "r").decode(av.Packet(video.data))
                self.assertEqual((pic.width, pic.height), (320, 180))
                await server.dispatch(Action("fixture", 3, Basis("r", 1, video.frame), "test", "{}"))
                receipt = await anext(server.events())
                self.assertEqual((receipt.action_id, receipt.status), ("fixture", "not_sent"))
                await server.close()
                self.assertEqual(await child.wait(), 0)
        finally:
            if child.returncode is None:
                child.terminate()
                await child.wait()

    @unittest.skipUnless(find_spec("av"), "requires optional PyAV")
    async def test_slow_decoder_keeps_new_independent_frame(self):
        import av

        client, server = await self.open()
        encoder = AvEncoder(fps=6)
        raw = BgraFrame(bytes(320*180*4), (0, 0, 320, 180))
        frames = [(replace(FRAME, seq=i, captured_ns=160_000_000*i,
                           capture_id=f"picture-{i}"), raw) for i in range(1, 8)]
        async with asyncio.timeout(3):
            async for packet in encoder.video(source(frames)):
                await client.send_video(packet)
                while server._joins["video"].serial < packet.frame.seq:
                    await asyncio.sleep(.002)
            latest = await anext(server.video())
            self.assertEqual(latest.frame, frames[-1][0])
            pic, = av.CodecContext.create("h264", "r").decode(av.Packet(latest.data))
            self.assertTrue(pic.key_frame)
            await server.close()
            self.assertEqual(server.dropped["video"], 6)

    async def test_signal_server_hostname_mismatch(self):
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()

        def handshake_error(loop, context):
            # The server sees a TLS client abort the handshake on purpose.
            if not isinstance(context.get("exception"), (ConnectionResetError, ssl.SSLError)):
                loop.default_exception_handler(context)

        loop.set_exception_handler(handshake_error)
        try:
            with self.assertRaises(ssl.SSLCertVerificationError):
                await connect(OFFER, host="127.0.0.1", port=self.listener.port,
                              tls=self.client_tls, config=self.config,
                              server_hostname="wrong-host.invalid")
            await asyncio.sleep(.02)
            self.assertFalse(self.listener._peers)
        finally:
            loop.set_exception_handler(previous)
