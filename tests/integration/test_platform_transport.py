"""Deterministic peers, fake media, no external connection or hardware."""
import asyncio
from dataclasses import replace
from threading import RLock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client.app.windows._panel import _SETUP
from client.media.h264 import annex_b
from client.session.audio import AudioSender
from client.session.tracks import MediaTracks
from client.session.video import VideoSender
from deployment.server import rejection
from transport import signaling as sig
from transport._native import Native
from transport.link import Client
from transport.media import Join, Sender, metadata
from transport.records import frame
from server.media import av
from shared.events import Audio, Video
from shared.protocol.failures import HandshakeRejected, MediaBackpressure, Rejection, error_tag
from shared.wire import encode
from tests.server.fakes import GRANT, SCOPE
from .test_combinations import POLICY
from .test_platform_contract import FRAME, SCREEN, sample


SDP = "\r\n".join((
    "a=fingerprint:sha-256 synthetic",
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
    "m=video 9 UDP/TLS/RTP/SAVPF 102", "a=mid:video", "a=sendonly",
    "a=rtpmap:102 H264/90000", "a=fmtp:102 packetization-mode=1",
    "m=audio 9 UDP/TLS/RTP/SAVPF 111", "a=mid:audio", "a=sendonly",
    "a=rtpmap:111 opus/48000/2", "a=fmtp:111 sprop-stereo=0; stereo = 0",
)).encode()


class Writer:
    def __init__(self, protocol):
        self.tls = NS(selected_alpn_protocol=lambda: protocol,
                      getpeercert=lambda **kw: b"client")
        self.data, self.closed = bytearray(), False

    def get_extra_info(self, key):
        return self.tls

    def write(self, data):
        self.data.extend(data)

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    async def wait_closed(self):
        pass


def read_stream(data):
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


class SetupTests(unittest.IsolatedAsyncioTestCase):
    def test_closed_reasons_and_permissions(self):
        self.assertEqual({error_tag(HandshakeRejected(r)) for r in Rejection}, set(_SETUP))
        offer = sample("macos")[0]
        for policy, expected in (({}, None), ({"platforms": ["windows"]}, None),
                                 ({"action_protocols": ["legacy"]}, None),
                                 ({"asr_socket": None}, Rejection.AUDIO),
                                 ({"allow_input": False}, Rejection.DENIED)):
            self.assertEqual(rejection(POLICY | policy, {1}, 1, offer), expected)
            self.assertEqual(rejection(POLICY | policy, {1}, 2, offer), Rejection.DENIED)

    def test_sdp_order_and_exact_policy(self):
        self.assertEqual(sig._sdp(SDP, GRANT, answer=False), SDP)
        for old, new in ((b"mid:video", b"mid:0"), (b"sendonly", b"sendrecv"),
                         (b"48000/2", b"48000/1"), (b"stereo = 0", b"stereo=1"),
                         (b"stereo = 0", b"stereo=0;stereo=0"),
                         (b"mid:audio", b"mid:audio\r\na=mid:other")):
            with self.assertRaises(PermissionError):
                sig._sdp(SDP.replace(old, new), GRANT, answer=False)
        with self.assertRaises(PermissionError):
            sig._sdp(SDP, replace(GRANT, audio=False), answer=False)

    async def test_reject_only_after_negotiation(self):
        offer = sample("linux")[0]
        for protocol in (None, "skydivelight-desktop-catalog/1", sig.TASK_ALPN):
            for allow, expected in ((False, Rejection.DENIED), (True, Rejection.CODEC)):
                server = sig.Listener(NS(timeout=1), lambda *args: allow, None)
                writer = Writer(protocol)
                records = frame(sig._PROFILE) + frame(encode(offer)) + frame(b"bad SDP")
                await server._incoming(read_stream(records), writer)
                self.assertTrue(writer.closed)
                if protocol == sig.TASK_ALPN:
                    self.assertEqual(server.rejection_counts, {expected.value: 1})
                    with self.assertRaises(HandshakeRejected) as error:
                        await sig._reply(read_stream(writer.data))
                    self.assertIs(error.exception.reason, expected)
                else:
                    self.assertFalse(writer.data)
        with self.assertRaises(HandshakeRejected) as error:
            await sig._reply(read_stream(frame(b"reject/1/secret")))
        self.assertNotIn("secret", str(error.exception))

    async def test_incompatible_action_profile_rejected_before_authorization(self):
        previous = b"skydivelight-rtc/4;h264-annexb-90000;opus-mono-48000-20;tls-control-display-map"
        with self.assertRaisesRegex(ValueError, "incompatible RTC media profile"):
            await sig._profile(read_stream(b""), previous)
        for prefix in (b"", b"inspect/", b"prepare/"):
            with self.subTest(prefix=prefix):
                authorize, inspect = Mock(), AsyncMock()
                listener = sig.Listener(NS(timeout=1), authorize, inspect)
                writer = Writer(sig.TASK_ALPN)
                data = frame(prefix + previous) + frame(encode(sample("windows")[0]))
                await listener._incoming(read_stream(data), writer)
                self.assertTrue(writer.closed)
                # The server reports only DENIED before the policy has run.
                self.assertEqual(listener.rejection_counts, {Rejection.DENIED.value: 1})
                with self.assertRaises(HandshakeRejected) as error:
                    await sig._reply(read_stream(writer.data))
                self.assertIs(error.exception.reason, Rejection.DENIED)
                inspect.assert_not_called()
                authorize.assert_not_called()

    def test_current_protocol_is_required(self):
        for protocol in (None, "skydivelight-desktop-catalog/9", "unknown"):
            with self.assertRaises(ValueError):
                sig._require_protocol(protocol)
        for protocol in sig.CATALOG_PROTOCOLS:
            sig._require_protocol(protocol)


class MediaTests(unittest.IsolatedAsyncioTestCase):
    def test_avcc_metadata_and_idr(self):
        sps, pps, idr = b"\x67a", b"\x68b", b"\x65c"
        sample = len(idr).to_bytes(4, "big") + idr
        au = annex_b(sample, parameter_sets=(sps, pps), restart=True)
        self.assertEqual(au, b"".join(b"\0\0\0\1" + n for n in (sps, pps, idr)))
        for bad in (sample, sample[:-1], b"\0\0\0\0", b"\0\0\0\2\x41a"):
            with self.assertRaises(ValueError):
                annex_b(bad, restart=True)
        sender, join = Sender("video"), Join("video", .35)
        for i, payload in enumerate((b"\0\0\0\1" + idr, au), 1):
            packet = Video(replace(FRAME, captured_ns=i*40_000_000, seq=i), payload)
            ts, meta = sender.describe(packet)
            self.assertIsNone(join.feed(ts, i, descriptor=metadata(meta)))
            self.assertEqual(join.feed(ts, i+.01, data=payload), packet if i == 2 else None)
        self.assertEqual(join.losses["waiting_for_idr"], 1)

    async def test_no_metadata_no_rtp_no_retry(self):
        lib = NS(rtcGetBufferedAmount=Mock(return_value=600_000), rtcSendMessage=Mock(return_value=0))
        native = NS(lib=lib, channels={"metadata": 1}, send_media=Mock())
        native.send = lambda lane, data: Native.send(native, lane, data)
        sender = Sender("audio")
        link = NS(_native=native, _senders={"audio": sender}, _check=lambda: None,
                  _check_media=lambda p: "audio", error=None)
        async def deliver(packet):
            Client._sample(link, packet)
        link.send_audio = deliver
        t = NS(signals=NS(finish=Mock()), grant=GRANT, video=NS(ended=False))
        p = Audio(SCOPE, 1, 20_000_000, 20_000_000, b"x", 0)
        self.assertIsNone(await MediaTracks._deliver(t, link, "audio", p))
        native.send_media.assert_not_called()
        t.signals.finish.assert_not_called()
        self.assertEqual(sender.serial, 1)
        lib.rtcGetBufferedAmount.return_value = 0
        self.assertTrue(await MediaTracks._deliver(t, link, "audio", replace(p, seq=2, captured_ns=40_000_000)))
        native.send_media.assert_called_once()
        self.assertEqual(sender.serial, 2)
        for exc in (BufferError(), ConnectionError(), MediaBackpressure()):
            link.error = ConnectionError() if isinstance(exc, MediaBackpressure) else None
            link.send_audio = AsyncMock(side_effect=exc)
            self.assertFalse(await MediaTracks._deliver(t, link, "audio", p))
            t.signals.finish.assert_called_once()
            t.signals.finish.reset_mock()

    async def test_video_skipped_gap_requires_new_ready(self):
        async def packets(*args):
            for i in (1, 2):
                yield Video(replace(FRAME, seq=i), b"data")
        desktop = NS(capture=NS(rect_for=lambda ref: SCREEN[0]), input=Mock())
        sender = VideoSender(GRANT, desktop, SCREEN)
        sender._packets = packets
        await sender.send(None, lambda: False, Mock(), AsyncMock(side_effect=[None, True]))
        desktop.input.video_gap.assert_called_once_with(1)
        self.assertFalse(sender.confirm(1))
        self.assertTrue(sender.confirm(2))

    async def test_audio_skip_marks_next_packet(self):
        async def stream(*args):
            for i in (1, 2):
                yield Audio(SCOPE, i, i*20_000_000, 20_000_000, b"x", 0)
        desktop = NS(capture=NS(samples=stream), encoder=NS(audio=stream))
        sender = AudioSender(GRANT, desktop, clock=lambda: 40_000_000, lock=RLock(),
                             age_ms=160, start_timeout=1, stall_timeout=1)
        deliver = AsyncMock(side_effect=[None, True])
        await sender.send(None, deliver, lambda: True, None, Mock())
        second = deliver.await_args.args[-1]
        self.assertEqual((sender.healthy, second.seq, second.discontinuity), (1, 2, 1))

    async def test_epoch_change_preserves_original_resampler_tail_identity(self):
        class DelayOne:
            pending = ()
            def push(self, packet):
                previous, self.pending = self.pending, (packet,)
                return previous

            def finish(self):
                previous, self.pending = self.pending, ()
                return previous

        async def stream():
            for i, epoch in enumerate((0, 0, 2, 2), 1):
                yield Audio(SCOPE, i, i*20_000_000, 20_000_000, b"x", epoch)
        with patch.object(av, "_Opus", DelayOne):
            source = NS(grant=GRANT, _timed_audio=stream)
            result = [(p.seq, p.epoch) async for p in av.Receiver.audio(source)]
        self.assertEqual(result, [(1, 0), (2, 0), (3, 2), (4, 2)])
