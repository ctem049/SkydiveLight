"""Private mappings, publication tickets and the byte-for-byte fallback path."""
import asyncio
import errno
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from inference.api import RGB
from inference.ipc import Grid
from inference.ipc.client import allocate_frames
from inference.ipc.frames import Frames
from inference.ipc.wire import Channel


def image(seq, value=7, height=256):
    return RGB(seq, 256, height, bytes([value]) * (256 * height * 3))


class Slots(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.grid = Grid(256, 256, count=1)

    def pair(self):
        owner = Frames.create(self.grid, self.folder)
        self.addCleanup(owner.close)
        reader = Frames(self.grid, owner.key, self.folder, owner=False)
        self.addCleanup(reader.close)
        owner.unlink()
        self.assertFalse(list(self.folder.iterdir()))
        return owner, reader

    def test_wrong_slot_order_shape_and_session(self):
        writer, reader = self.pair()
        other, second = self.pair()
        self.assertNotEqual(other.key, writer.key)
        data = image(0)
        ticket = writer.publish(data)
        self.assertIsNone(writer.publish(data))
        with self.assertRaises(ValueError):
            reader.publish(data)
        for target, params in [(reader, (0, 256, 288, *ticket)), (reader, (1, 256, 256, *ticket)),
                               (second, (0, 256, 256, *ticket)), (writer, (0, 256, 256, *ticket)),
                               (reader, (0, 256, 256, -1, 1)), (reader, (0, 256, 256, True, 1))]:
            with self.assertRaises(ValueError):
                target.consume(*params)
        previous = reader.consume(0, 256, 256, *ticket)
        self.assertEqual(previous, data.pixels)
        new_ticket = writer.publish(image(0, 99))
        with self.assertRaises(ValueError):
            reader.consume(0, 256, 256, *ticket)
        self.assertEqual(reader.consume(0, 256, 256, *new_ticket), image(0, 99).pixels)
        self.assertEqual(previous, data.pixels)

    def test_invalid_layout_key_and_unclaimed_mapping_cleanup(self):
        for n in (0, True, 9):
            with self.assertRaises(ValueError):
                Grid(256, 256, n)
        with self.assertRaises(ValueError):
            Frames(self.grid, "../invalid", self.folder, owner=False)
        owner = Frames.create(self.grid, self.folder)
        owner.close()
        owner.close()
        self.assertFalse(list(self.folder.iterdir()))

    @unittest.skipUnless(sys.platform == "darwin" and not hasattr(os, "posix_fallocate"),
                         "Darwin F_PREALLOCATE fallback")
    def test_partial_macos_reservation_is_never_published(self):
        with patch("fcntl.fcntl", return_value=bytes(32)), patch("os.ftruncate") as truncate:
            with self.assertRaises(OSError) as error:
                Frames.create(self.grid, self.folder)
        self.assertEqual(error.exception.errno, errno.ENOSPC)
        truncate.assert_not_called()
        self.assertFalse(list(self.folder.iterdir()))

    async def test_cancel_allocation_without_blocking_other_connections_or_leaking(self):
        entered, released = asyncio.Event(), asyncio.Event()
        gate = threading.Event()
        loop = asyncio.get_running_loop()
        create = Frames.create

        def delayed(grid, folder):
            loop.call_soon_threadsafe(entered.set)
            if not gate.wait(2):
                raise TimeoutError("blocked event loop")
            mapping = create(grid, folder)
            close = mapping.close

            def release():
                close()
                released.set()

            mapping.close = release
            return mapping

        with patch.object(Frames, "create", side_effect=delayed):
            task = asyncio.create_task(allocate_frames(self.grid, self.folder))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                gate.set()
            await asyncio.wait_for(released.wait(), 2)
        self.assertFalse(list(self.folder.iterdir()))

    async def test_mixed_transfer_when_slot_busy_or_grid_changes(self):
        class Pipe:
            def __init__(self):
                self.stream = asyncio.StreamReader()

            def is_closing(self):
                return False

            def write(self, data):
                self.stream.feed_data(data)

        for enabled in (False, True):
            pipe = Pipe()
            sender, receiver = Channel(None, pipe), Channel(pipe.stream, None)
            if enabled:
                sender.frames, receiver.frames = self.pair()
            payload = (image(2, 10), image(3, 20), image(4, 30, 288))
            sender.write("turn", images=payload)
            got = await receiver.read(allow_frames=True)
            self.assertEqual(got["images"], payload)
            self.assertEqual((sender.shared_images, sender.inline_images),
                             (1, 2) if enabled else (0, 3))
            sender.write("append", images=[image(5)])
            self.assertEqual((await receiver.read(allow_frames=True))["images"], (image(5),))
            self.assertEqual(sender.shared_images, 2 if enabled else 0)
