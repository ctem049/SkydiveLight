"""Stream ordered, endpointed PCM segments to the configured ASR backend."""
import asyncio
import base64
import io
import json
import re
import struct
import wave


_BLOCK = struct.Struct("<320h")


def wav(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(pcm)
    return buf.getvalue()


class Transcriber:
    """Own the entire HTTP exchange, including early exits from the SSE reader."""

    def __init__(self, client, model):
        self.client, self.model = client, model

    async def __call__(self, pcm, preview):
        fields = dict(model=self.model, stream="true", temperature="0", response_format="json")
        files = {"file": ("speech.wav", wav(pcm), "audio/wav")}
        request = None
        stopped, text = False, ""
        async with self.client.stream("POST", "/v1/audio/transcriptions", data=fields, files=files) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    if stopped:
                        return text.strip()
                    break
                event = json.loads(data)
                request = request or event["id"]
                if (not request or event["id"] != request or event["model"] != self.model
                        or stopped or len(event["choices"]) != 1):
                    raise ValueError("unbound transcription")
                choice = event["choices"][0]
                delta = choice.get("delta", {}).get("content") or ""
                text += delta
                if len(text) > 2000:
                    raise ValueError("transcription too long")
                if delta:
                    preview(text)
                if choice.get("finish_reason") is not None:
                    if choice["finish_reason"] != "stop":
                        raise ValueError("incomplete transcription")
                    stopped = True
        raise ConnectionError("missing transcription terminal")


class Sentence:
    """One current decode and one replaceable pending position, never a PCM backlog."""

    def __init__(self, uid, decode, emit, settings, partial_blocks, silent_blocks=100):
        self.uid, self.decode, self.emit = uid, decode, emit
        self.settings, self.partial_blocks = settings, partial_blocks
        self.silent_blocks = min(silent_blocks, settings.window)
        self.threshold = 320 * 32768 ** 2 * 10 ** (settings.voice_dbfs / 10)
        self.pcm = bytearray()
        self.seq = self.voice = self.revision = self.requested = 0
        self.ending = self.done = False
        self.confirmed = None
        self.task = None

    def report(self, kind, **data):
        if not self.done:
            self.emit(dict(uid=self.uid, kind=kind, seq=self.seq, voice=self.voice,
                           rev=self.revision, **data))

    def add(self, seq, block):
        if self.done or self.ending:
            return
        if (type(seq) is not int or seq != self.seq + 1 or seq > self.settings.max_packets
                or len(block) != _BLOCK.size):
            raise ValueError("invalid PCM packet")
        self.pcm.extend(block)
        self.seq = seq
        if sum(x*x for x in _BLOCK.unpack(block)) > self.threshold:
            if not self.voice:
                self.report("speech_start")
            self.voice = seq
            self.confirmed = None
            if seq - self.requested >= self.partial_blocks:
                self._request()
        elif self.voice and self.voice + 1 == seq:
            self._request()
        elif not self.voice and seq >= self.silent_blocks:
            self.finish("no_speech")
        # The sender owns the endpoint and the overlap window. Silence alone
        # must not turn a provisional reply into a confirmed instruction.

    def end(self):
        if self.done or self.ending:
            return
        self.ending = True
        if not self.voice:
            self.finish("no_speech")
        elif self.confirmed is not None:
            self._confirm()
        else:
            self._request()

    def finish(self, kind, **data):
        self.revision += 1
        self.report(kind, **data)
        self.done = True

    def _confirm(self):
        if self.confirmed:
            self.finish("final", text=self.confirmed)
        else:
            self.finish("no_speech")

    def _request(self):
        self.requested = self.voice
        if self.confirmed is None and (not self.task or self.task.done()):
            self.task = asyncio.create_task(self._decode())

    async def _decode(self):
        while not self.done:
            basis = self.voice
            self.requested = basis

            def partial(text):
                if self.requested == basis and text.strip():
                    self.revision += 1
                    self.report("partial", text=text)

            try:
                text = await self.decode(bytes(self.pcm), partial)
            except Exception as exc:
                if self.ending and self.voice == basis:
                    self.finish("error", reason=type(exc).__name__)
                    return
                if self.requested == basis:
                    return  # a later endpoint may still produce a valid final
            else:
                if self.voice == basis:
                    self.confirmed = text
                    if self.ending:
                        self._confirm()
                    return
            if self.requested == basis:
                return

    async def close(self):
        self.done = True
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


async def stream(reader, writer, decode, settings, partial_blocks, silent_blocks=100, *,
                 sentence_factory=Sentence):
    current = None

    def emit(event):
        writer.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")

    try:
        while line := await asyncio.wait_for(reader.readline(), settings.idle_timeout * 2):
            req = json.loads(line)
            op, uid = req["op"], req["uid"]
            if op == "start":
                if (not re.fullmatch("[a-zA-Z0-9_-]{1,64}", uid) or req.get("mode") != "auto"
                        or current and (not current.done or uid == current.uid)):
                    raise ValueError("invalid recognition window")
                if current:
                    await current.close()
                current = sentence_factory(uid, decode, emit, settings, partial_blocks, silent_blocks)
                current.report("ready")
            elif not current or uid != current.uid:
                raise ValueError("foreign speech command")
            elif op == "audio":
                current.add(req["seq"], base64.b64decode(req["pcm"], validate=True))
            elif op == "end":
                current.end()
            elif op == "cancel":
                await current.close()
            else:
                raise ValueError("unknown speech command")
            await asyncio.wait_for(writer.drain(), settings.write_timeout)
    finally:
        if current:
            await current.close()
