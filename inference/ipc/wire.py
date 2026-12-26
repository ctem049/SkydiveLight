"""Ordered metadata and optionally negotiated lossless RGB."""

import asyncio
from collections import OrderedDict
from dataclasses import asdict
import json
from struct import Struct
from . import pixels
from .network import Clock

from ..api import (
    Content, Delta, Finished, HistoryRef, HistoryUnavailable, Prefilled, Progress,
    Revision, RGB, Sampling, Speculation, ToolFragment,
)

VERSION = 3
_HEADER = Struct("!I")
_MAX_JSON = 16 << 20
_ERRORS = {t.__name__: t for t in (
    HistoryUnavailable, BufferError, ValueError, RuntimeError, TypeError, TimeoutError,
)}


def _encode(header):
    return json.dumps(header, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class _Reuse:
    """Mirror an LRU on one ordered stream. Retain bytes only on the receiver."""
    def __init__(self, capacity=128 << 20):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.size = 0

    def remember(self, key, image=None):
        if key in self.entries:
            self.entries.move_to_end(key)
            return True
        self.entries[key] = image
        self.size += key[1] * key[2] * 3
        return False

    def trim(self):
        # The current packet already owns its RGB. Evict after the whole ordered
        # replay so one miss cannot evict every subsequent hit in the same packet.
        while self.size > self.capacity or len(self.entries) > 128:
            (_, w, h, _), _ = self.entries.popitem(last=False)
            self.size -= w * h * 3


class Channel:
    """Call write atomically on one event loop. The streaming producer drains separately."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer
        self.frames = None
        self.shared_images = self.inline_images = 0
        self.reused_images = self.rgb_bytes = 0
        self.sent, self.received = _Reuse(), _Reuse()
        self.clock = Clock()
        self.optimize = False
        self.network_stream = False
        self._previous = None
        self._out = None
        self.wire_bytes = 0

    def write(self, kind, *, images=(), **body):
        if self._out is not None or kind == "prepare_image" or (images and (self.optimize or self.network_stream)):
            # An append may be followed immediately by read, cancel or release.
            # Preserve packet order while allowing the model event reader to run.
            self._out = asyncio.create_task(self._write_async(self._out, kind, tuple(images), body))
            self._out.add_done_callback(_observe)
        else:
            self._emit(self._pack(kind, images, body))

    def prepare_image(self, request, image):
        """Never enqueue speculative traffic behind another outstanding write."""
        if self._out is not None or self.writer.is_closing():
            return False
        self.write("prepare_image", request=request, images=(image,))
        return True

    async def _write_async(self, previous, kind, images, body):
        try:
            if previous:
                await previous
            header, inline = await asyncio.to_thread(self._pack, kind, images, body)
            if not self.writer.is_closing():
                self.writer.write(header)
                for data in inline:
                    self.wire_bytes += len(data)
                    for start in range(0, len(data), 262144):
                        self.writer.write(memoryview(data)[start:start + 262144])
                        await self.writer.drain()
                await self.writer.drain()
        except Exception:
            # A partial ordered stream can never safely be retried.
            self.writer.close()
            raise
        finally:
            if self._out is asyncio.current_task():
                self._out = None

    def _pack(self, kind, images, body):
        payload = tuple(images)
        header = dict(kind=kind, **body)
        inline = []
        if payload:
            # Validate metadata before publishing any slot. Reserve space for the largest ticket.
            rows = [[im.seq, im.width, im.height, im.cache_key(''), None] for im in payload]
            header["frames"] = rows
            reserve = 8192 if self.optimize else 32
            if len(_encode(header)) + reserve * len(payload) > _MAX_JSON:
                raise ValueError("IPC metadata too large")
            for row, image in zip(rows, payload):
                key = (None if self.optimize else image.seq, *row[1:4])
                if self.sent.remember(key):
                    row[4] = "cached"
                    self.reused_images += 1
                    continue
                self.rgb_bytes += len(image.pixels)
                reference = self.frames.publish(image) if self.frames else None
                row[4] = reference
                if reference is None:
                    data = image.pixels
                    if self.optimize:
                        row[4], data = pixels.encode(data, self._previous)
                    inline.append(data)
                if self.optimize:
                    self._previous = image.pixels
            self.sent.trim()
            self.inline_images += len(inline)
            self.shared_images += sum(isinstance(row[4], (tuple, list)) for row in rows)
        raw = _encode(header)
        if len(raw) > _MAX_JSON:
            raise ValueError("IPC metadata too large")
        return _HEADER.pack(len(raw)) + raw, inline

    def _emit(self, packet):
        if self.writer.is_closing():
            raise ConnectionError("resident connection closed")
        header, inline = packet
        self.writer.write(header)
        for data in inline:
            self.wire_bytes += len(data)
            self.writer.write(data)

    async def send(self, kind, **body):
        self.write(kind, **body)
        if self._out is not None:
            await asyncio.shield(self._out)
        await self.writer.drain()

    async def read(self, *, allow_frames=False):
        try:
            length, = _HEADER.unpack(await self.reader.readexactly(_HEADER.size))
            if not 0 < length <= _MAX_JSON:
                raise ConnectionError("invalid IPC header length")
            packet = json.loads(await self.reader.readexactly(length))
            if not isinstance(packet, dict) or not isinstance(packet.get("kind"), str):
                raise ConnectionError("invalid IPC header")
            if "frames" in packet:
                if not allow_frames:
                    raise ConnectionError("unexpected RGB payload")
                images = []
                for seq, width, height, digest, ref in packet.pop("frames"):
                    if (type(width) is not int or type(height) is not int or width <= 0
                            or height <= 0 or width * height > RGB.MAX_PIXELS):
                        raise ConnectionError("invalid RGB payload size")
                    if type(seq) is not int or not isinstance(digest, str) or len(digest) != 64:
                        raise ConnectionError("invalid RGB identity")
                    key = None if self.optimize else seq, width, height, digest
                    if ref == "cached":
                        if key not in self.received.entries:
                            raise ConnectionError("unavailable RGB reference")
                        self.received.entries.move_to_end(key)
                        old = self.received.entries[key]
                        images.append(old if old.seq == seq else old.resequence(seq))
                        continue
                    size = width * height * 3
                    if ref is None:
                        data = await self.reader.readexactly(size)
                    elif self.optimize and type(ref) is dict:
                        data = await self.reader.readexactly(pixels.payload_size(ref, size))
                        data = await asyncio.to_thread(pixels.decode, ref, data, size, self._previous)
                    elif self.frames and type(ref) is list and len(ref) == 2:
                        data = self.frames.consume(seq, width, height, *ref)
                    else:
                        raise ConnectionError("unnegotiated frame reference")
                    image = RGB(seq, width, height, data)
                    actual = (await asyncio.to_thread(image.cache_key, "")
                              if self.optimize or self.network_stream else image.cache_key(""))
                    if actual != digest:
                        raise ConnectionError("RGB content mismatch")
                    if self.optimize:
                        self._previous = image.pixels
                    self.received.remember(key, image)
                    images.append(image)
                self.received.trim()
                packet["images"] = tuple(images)
            return packet
        except asyncio.IncompleteReadError as exc:
            raise ConnectionError("resident connection lost") from exc

    async def expect(self, kind):
        packet = await self.read()
        if packet["kind"] == "error":
            raise remote_error(packet)
        if packet["kind"] != kind:
            raise ConnectionError("unexpected resident reply")
        return packet

    def shutdown(self):
        self.writer.close()
        if self.frames:
            if self._out is None:
                self.frames.close()
            else:
                # The packing worker can still hold a slot until publication.
                self._out.add_done_callback(lambda _: self.frames.close())

    async def close(self):
        self.shutdown()
        if self._out:
            await asyncio.gather(self._out, return_exceptions=True)
        try:
            await self.writer.wait_closed()
        except ConnectionError:
            pass


def _observe(task):
    if not task.cancelled():
        task.exception()


def failure(exc):
    # Do not forward traces or arbitrary engine output, which may contain private reasoning.
    name = type(exc).__name__
    if name not in _ERRORS:
        return dict(code="RuntimeError", detail="resident generation failed")
    return dict(code=name, detail=str(exc)[:512])


def remote_error(packet):
    return _ERRORS.get(packet["code"], RuntimeError)(packet["detail"])


def unpack_result(row):
    history = row.get("history")
    row["history"] = HistoryRef(**history) if history else None
    if "revisions" not in row:
        return Prefilled(**row)
    row["revisions"] = tuple(Revision(**{**rev, "progress": Progress(**rev["progress"]),
                                        "vision": tuple(map(tuple, rev.get("vision", ())))})
                             for rev in row["revisions"])
    row["options"] = Sampling(**row["options"])
    if row["speculation"] is not None:
        row["speculation"] = Speculation(**row["speculation"])
    for name in ("committed_calls", "interrupted_calls"):
        row[name] = tuple(row[name])
    return Finished(**row)


def write_event(link, event):
    link.write("event", tag=type(event).__name__, event=asdict(event))


def unpack_event(packet):
    row = packet["event"]
    if packet["tag"] == "Delta":
        row["token_ids"] = tuple(row["token_ids"])
        return Delta(**row)
    return {"Content": Content, "ToolFragment": ToolFragment}[packet["tag"]](**row)
