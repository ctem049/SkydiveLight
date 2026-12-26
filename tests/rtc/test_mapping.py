"""Media identity tests use deliberately tiny synthetic NALs, not real tracks."""

from dataclasses import replace
import unittest

from transport.media import Join, Sender, metadata
from transport.signaling import _sdp
from shared.events import Audio, FrameRef, Grant, Scope, Video

SCOPE = Scope("map", 2)
IDR = b"\0\0\1\x67s\0\0\1\x68p\0\0\1\x65i"
P = b"\0\0\1\x41p"


def frame(n, data=IDR):
    return Video(FrameRef(SCOPE, n, f"id-{n}", n * 40_000_000, 320, 180), data)


class Binding(unittest.TestCase):
    def setUp(self):
        self.join = Join("video", 0.25)
        self.sender = Sender("video")

    def map(self, packet, t=0.0):
        ts, record = self.sender.describe(packet)
        self.assertIsNone(self.join.feed(ts, t, descriptor=metadata(record)))
        return ts

    def test_both_orders_and_canonical_start_codes(self):
        first, second = frame(1), frame(3, P)
        ts1 = self.map(first)
        ts2, record = self.sender.describe(second)
        # RTP for a later sample beats metadata and the preceding RTP sample.
        self.assertIsNone(self.join.feed(ts2, 0.01, data=P))
        long_start = IDR.replace(b"\0\0\1", b"\0\0\0\1")
        self.assertEqual(self.join.feed(ts1, 0.02, data=long_start),
                         replace(first, data=long_start))
        self.assertEqual(self.join.feed(ts2, 0.03, descriptor=metadata(record)), second)
        self.assertEqual(self.join.bytes, 0)
        self.assertIsNone(self.join.feed(ts2, 0.04, descriptor=metadata(record)))

    def test_missing_metadata_and_corrupt_or_unresolved_reference(self):
        ts = self.map(frame(1))
        self.assertEqual(self.join.feed(ts, 0, data=IDR), frame(1))
        ts, _ = self.sender.describe(frame(2, P))
        self.assertIsNone(self.join.feed(ts, 0, data=P))
        self.assertIsNone(self.join.feed(self.map(frame(3, P)), 0, data=P))
        self.assertIsNone(self.join.feed(self.map(frame(4)), 0, data=IDR[:-1]))
        self.assertIsNone(self.join.feed(self.map(frame(5, P)), 0, data=P))
        self.assertEqual(self.join.feed(self.map(frame(6)), 0, data=IDR), frame(6))
        self.assertEqual(self.join.feed(self.map(frame(7, P)), 0, data=P), frame(7, P))
        self.join.expire(0.3)
        self.assertEqual((self.join.bytes, len(self.join.pending)), (0, 0))

    def test_ttl_and_late_descriptor(self):
        ts, description = self.sender.describe(frame(1))
        self.join.feed(ts, 0, data=IDR)
        self.assertIsNone(self.join.feed(ts, .5, descriptor=metadata(description)))
        self.assertEqual(self.join.feed(self.map(frame(2), .5), .5, data=IDR), frame(2))
        self.assertIsNone(self.join.feed(ts, .51, data=IDR))

    def test_duplicate_rtp_and_scope_clock_conflict(self):
        ts, record = self.sender.describe(frame(1))
        self.join.feed(ts, 0, data=IDR)
        self.join.feed(ts, .01, data=IDR)
        self.assertEqual(self.join.feed(ts, .02, descriptor=metadata(record)), frame(1))
        with self.assertRaises(ValueError):
            self.sender.describe(frame(1))
        with self.assertRaises(ValueError):
            metadata(record[:14])
        with self.assertRaises(ValueError):
            metadata(record[:15] + bytes([record[15] ^ 1]) + record[16:])

    def test_bounded_and_mismatched_timestamps(self):
        join = Join("video", .3, capacity=2, byte_limit=16)
        for n in range(100):
            join.feed(n, 0, data=b"123456789")
        self.assertLessEqual(join.bytes, 16)
        self.assertLessEqual(len(join.pending), 2)
        ts, message = self.sender.describe(frame(1))
        self.assertIsNone(join.feed(ts + 1, 0, descriptor=metadata(message)))

    def test_audio_gap_preserves_epoch_and_slot(self):
        sender, join = Sender("audio"), Join("audio", .3)
        for seq in (1, 2, 5):
            chunk = Audio(SCOPE, seq, seq*20_000_000, 20_000_000, b"abc", 7)
            ts, message = sender.describe(chunk)
            join.feed(ts, 0, descriptor=metadata(message))
            if seq != 2:
                self.assertEqual(join.feed(ts, .1, data=chunk.data), chunk)

    def test_reject_undeclared_sdp_and_direction(self):
        video = (b"a=fingerprint:sha-256 test\r\n"
                 b"m=video 9000 UDP/TLS/RTP/SAVPF 102\r\na=mid:video\r\n"
                 b"a=sendonly\r\na=rtpmap:102 H264/90000\r\na=fmtp:102 packetization-mode=1\r\n"
                 b"m=application 9000 UDP/DTLS/SCTP webrtc-datachannel\r\n")
        grant = Grant(SCOPE, True, False, False, False)
        self.assertEqual(_sdp(video, grant, answer=False), video)
        for bad in (video.replace(b"sendonly", b"recvonly"), video.replace(b"H264", b"VP8"),
                    video.replace(b"mode=1", b"mode=0"),
                    video + b"m=audio 9000 UDP/TLS/RTP/SAVPF 111\r\n"):
            with self.assertRaises(PermissionError):
                _sdp(bad, grant, answer=False)
