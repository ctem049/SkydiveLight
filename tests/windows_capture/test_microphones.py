"""Fake Win32 boundary only. No endpoint enumeration or device access."""

from pathlib import Path
import unittest
from unittest.mock import patch

from client.platform.windows.capture import Microphone, WindowsCapture, microphones
from client.platform.windows.capture.device import NativeDevice
from shared.events import Grant, Scope

GRANT = Grant(Scope("synthetic-mic", 1), False, True, False, False)


class Stub:
    def __init__(self):
        self.default = "test-A"
        self.active = {"test-A", "test-B"}
        self.queries = []
        self.opened = []

    def skydivelight_microphones(self, only_default, notify):
        self.queries.append(only_default)
        for index in sorted(self.active):
            if not only_default or index == self.default:
                notify(index, "模拟 " + index, index == self.default)
        return 0

    def skydivelight_audio_for(self):
        raise AssertionError("unexpected call beyond test boundary")

    def run(self, function, args, stop, deliver):
        assert function == self.skydivelight_audio_for
        key, = args
        endpoint = key.value
        self.opened.append(endpoint)
        if endpoint not in self.active:
            raise OSError("device unavailable")
        deliver(1, len(self.opened) * 20_000_000, 0, 0, None, bytes(1920), 1920)


class Library(unittest.TestCase):
    def test_mismatched_explicit_library_requests_rebuild_without_replacement(self):
        from client.platform.windows.capture import device

        explicit = Path(__file__).resolve()
        with patch.object(device.sys, "platform", "win32"), patch.object(
                device.ct, "CDLL", return_value=object()) as load:
            with self.assertRaisesRegex(OSError, r"skydivelight_microphones.*Rebuild skydivelight_capture\.dll"):
                device.worker_microphones(dll=explicit)
        load.assert_called_once_with(str(explicit))


class Endpoints(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stub = Stub()
        self.enterContext(patch.object(NativeDevice, "_load", return_value=self.stub))
        self.enterContext(patch("client.platform.windows.capture.device._run", self.stub.run))

    async def open(self, capture):
        items = [item async for item in capture.samples(GRANT)]
        self.assertEqual(len(items), 1)
        self.assertTrue(capture.join())

    async def test_device_callback_carries_independent_continuity_flags(self):
        def run(function, args, stop, deliver):
            for seq, flags in enumerate((0, 1, 2, 4, 7, 0), 1):
                deliver(seq, seq * 20_000_000, flags, 0, None, bytes(1920), 1920)

        capture = WindowsCapture(endpoint_id="test-A")
        self.addCleanup(capture.stop)
        with patch("client.platform.windows.capture.device._run", run):
            masks = [block.discontinuity async for _, block in capture.samples(GRANT)]
        self.assertEqual(masks, [0, 1, 2, 4, 7, 0])
        self.assertTrue(capture.join())

    async def test_only_explicit_device_list(self):
        self.assertEqual(microphones(), (
            Microphone("test-A", "模拟 test-A", True),
            Microphone("test-B", "模拟 test-B", False),
        ))
        self.assertEqual(self.stub.queries, [0])
        self.assertFalse(self.stub.opened)

    async def test_default_is_pinned_after_first_authorized_open(self):
        capture = WindowsCapture()
        self.assertIsNone(capture.endpoint_id)
        self.assertEqual(self.stub.queries, [])
        await self.open(capture)
        self.assertEqual(capture.endpoint_id, "test-A")
        self.stub.default = "test-B"
        await self.open(capture)
        self.stub.active.remove("test-A")
        with self.assertRaisesRegex(OSError, "device unavailable"):
            await self.open(capture)
        self.assertEqual(self.stub.queries, [1])
        self.assertEqual(self.stub.opened, ["test-A"] * 3)
        capture.stop()

    async def test_explicit_endpoint_never_resolves_the_default(self):
        capture = WindowsCapture(endpoint_id="test-B")
        self.assertEqual(capture.endpoint_id, "test-B")
        await self.open(capture)
        self.stub.active.remove("test-B")
        with self.assertRaisesRegex(OSError, "device unavailable"):
            await self.open(capture)
        self.assertEqual(self.stub.queries, [])
        self.assertEqual(self.stub.opened, ["test-B", "test-B"])
        capture.stop()

    def test_bad_selection_is_rejected_locally(self):
        for value in ("", "x\x00y", False, 3):
            with self.assertRaises(ValueError):
                WindowsCapture(endpoint_id=value)
        self.assertFalse(self.stub.queries)
        self.assertFalse(self.stub.opened)
