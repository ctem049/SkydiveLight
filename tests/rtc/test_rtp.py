"""Out-of-order synthetic packets, no sockets."""

from struct import pack
import unittest

from transport.media import Join, Sender, metadata
from transport.rtp import Fragment, Fragments, read_rtp
from tests.rtc.test_mapping import frame, IDR, P


class Reorder(unittest.TestCase):
    def setUp(self):
        self.join = Join("video", 0.2)
        self.sender = Sender("video")

    def push(self, timestamp, sequence, data, marker=False, now=0):
        part = Fragment(71, timestamp, sequence, marker, data)
        return self.join.feed(timestamp, now, fragment=part)

    def test_early_marker_and_sequence_wrap(self):
        original = b"\0\0\0\1\x67s\0\0\0\1\x68p\0\0\0\1\x65abcd"
        ts, record = self.sender.describe(frame(1, original))
        self.assertIsNone(self.push(ts, 1, b"\x7c\x45cd", True))
        self.assertIsNone(self.join.feed(ts, 0, descriptor=metadata(record)))
        self.assertIsNone(self.push(ts, 65535, b"\x68p"))
        self.assertIsNone(self.push(ts, 0, b"\x7c\x85ab"))
        self.assertIsNone(self.push(ts, 0, b"\x7c\x85ab"))
        self.assertEqual(self.push(ts, 65534, b"\x67s"), frame(1, original))
        self.assertEqual(self.join.repaired, 1)
        self.assertEqual(self.join.bytes, 0)

    def test_missing_first_nal_cannot_advance_to_a_different_frame(self):
        ts, record = self.sender.describe(frame(1))
        self.join.feed(ts, 0, descriptor=metadata(record))
        self.assertIsNone(self.push(ts, 102, b"\x65i", True))
        self.assertIsNone(self.push(ts, 101, b"\x68p"))
        self.assertIsNone(self.push(ts+1, 100, b"\x67s"))
        self.join.expire(.3)
        self.assertEqual(self.join.losses["incomplete"], 1)
        self.assertEqual(self.join.losses["missing_mapping"], 1)
        self.assertIsNone(self.push(ts, 100, b"\x67s", now=.4))

    def test_fragment_gap_recovery_only_at_complete_idr(self):
        ts, record = self.sender.describe(frame(1))
        self.join.feed(ts, 0, descriptor=metadata(record))
        self.assertIsNone(self.push(ts, 4, b"\x7c\x45i", True))
        ts, record = self.sender.describe(frame(2, P))
        self.join.feed(ts, .05, descriptor=metadata(record))
        self.assertIsNone(self.push(ts, 5, b"\x41p", True, .06))
        ts, record = self.sender.describe(frame(3))
        self.join.feed(ts, .08, descriptor=metadata(record))
        stap = b"\x78\0\x02\x67s\0\x02\x68p\0\x02\x65i"
        packet = self.push(ts, 6, stap, True, .09)
        self.assertEqual(packet.frame, frame(3).frame)
        self.assertEqual(packet.data.replace(b"\0\0\0\1", b"\0\0\1"), IDR)

    def test_duplicate_conflict_and_holes(self):
        fragments = Fragments()
        for seq, marker, data in [(1, False, b"\x67a"), (3, True, b"\x65b")]:
            fragments.add(Fragment(1, 1, seq, marker, data))
        self.assertIsNone(fragments.assemble(None))
        fragments.add(Fragment(1, 1, 1, False, b"\x67conflict"))
        fragments.add(Fragment(1, 1, 2, False, b"\x68c"))
        self.assertIsNone(fragments.assemble(None))

    def test_padding_extension_and_malformed_header(self):
        data = pack("!BBHII", 0xb0, 0xe6, 65000, 22, 123)
        data += b"\x10\0\0\1abcd\x65z\0\2"
        self.assertEqual(read_rtp(data, 102), Fragment(123, 22, 65000, True, b"\x65z"))
        for bad in (b"", data[:14], data[:-1] + b"\x80", data[:1] + b"\x01" + data[2:]):
            with self.assertRaises(ValueError):
                read_rtp(bad, 102)
