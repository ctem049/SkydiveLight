"""One authorized PCM stream per connection, one wire UID per recognition window."""

import asyncio
from base64 import b64encode
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass
import json
from math import isfinite
import re
from secrets import token_hex
from struct import Struct

from shared.events import Audio, Scope

from . import Transcript


_PCM = Struct("<320h")
_PACKET_MS = 20
_WORD = r"[A-Za-z0-9_'’\-]+"
_PUNCTUATION = " ，。,.!?！？"
Connect = Callable[[], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]]


@dataclass(frozen=True, slots=True)
class SpeechSettings:
    voice_dbfs: float = -45
    silence_ms: int = 300
    window: int = 400
    overlap: int = 32
    max_packets: int = 600
    connect_timeout: float = 8
    ready_timeout: float = 8
    write_timeout: float = 3
    idle_timeout: float = 15
    final_timeout: float = 5
    close_timeout: float = 3

    def __post_init__(self):
        if (type(self.voice_dbfs) not in (int, float) or not isfinite(self.voice_dbfs)
                or self.voice_dbfs > 0):
            raise ValueError("invalid voice threshold")
        if (any(type(n) is not int for n in
                (self.silence_ms, self.window, self.overlap, self.max_packets))
                or self.silence_ms <= 0 or self.silence_ms % _PACKET_MS
                or not 0 <= self.overlap < self.window <= self.max_packets):
            raise ValueError("invalid speech window")
        for value in (self.connect_timeout, self.ready_timeout, self.write_timeout,
                      self.idle_timeout, self.final_timeout, self.close_timeout):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("invalid speech timeout")

    @property
    def quiet_packets(self):
        return self.silence_ms // _PACKET_MS


def join_text(prefix: str, suffix: str, settings: SpeechSettings) -> str:
    """Deduplicate only a short boundary match, never an English word fragment."""
    if not prefix or not suffix:
        return prefix or suffix
    left = prefix.rstrip(_PUNCTUATION)
    right = suffix.lstrip()
    if settings.overlap:
        if re.search("[a-zA-Z0-9]$", left) or re.match("[a-zA-Z0-9]", right):
            last, first = re.search(_WORD + "$", left), re.match(_WORD, right)
            if (last and first and last[0] == first[0] and 2 <= len(first[0]) <= 12
                    and right[first.end():].strip(_PUNCTUATION)):
                return left + right[first.end():]
        else:
            estimate = round(min(len(left), 48) * settings.overlap / settings.window) + 1
            bound = min(len(left), len(right), max(2, min(12, estimate)))
            for size in range(2, bound + 1):
                if left.endswith(right[:size]):
                    return left + right[size:]
    return prefix.rstrip() + " " + right


class _Utterance:
    """Logical sentence state spans wire IDs when the speaker outlasts a window."""

    def __init__(self, scope, uid, settings):
        self.scope, self.uid, self.settings = scope, uid, settings
        self.active = self.damaged = self.preview = False
        self.quiet = self.base = 0
        self.latest = -1
        self.prefix = ""

    def withdraw(self):
        if self.preview:
            self.preview = False
            self.latest += 1
            return Transcript(self.scope, self.uid, self.latest, "retract", "")

    def observe(self, voiced, gap):
        retract = None
        if gap and self.active and self.quiet < 3:
            self.damaged = True
            retract = self.withdraw()
        if voiced:
            self.active = True
            self.quiet = 0
        else:
            self.quiet += 1
        return retract

    def result(self, event, rolling=False):
        kind = event["kind"]
        if kind == "no_speech":
            if self.prefix and not self.damaged:
                raise ValueError("unconfirmed speech across windows")
            return self.withdraw()
        self.active = True
        if self.damaged:
            return None
        rev, text = event.get("rev"), event.get("text")
        if type(rev) is not int or rev < 0 or not isinstance(text, str):
            raise ValueError("invalid recognition revision")
        revision = self.base + rev
        if kind != "final" and revision <= self.latest:
            return None
        text = "".join(" " if c.isspace() else c for c in text).strip()
        if text:
            text = join_text(self.prefix, text, self.settings)
        if not text or not text.isprintable() or len(text) > 2000:
            if kind == "final":
                raise ValueError("invalid confirmed speech")
            return None
        # A terminal confirmation must supersede even an identical candidate.
        self.latest = max(self.latest + 1, revision)
        if rolling:
            if len(text) > 1900:
                raise ValueError("speech exceeds window continuation limit")
            self.prefix, self.base = text, self.latest
        self.preview = kind != "final" or rolling
        return Transcript(self.scope, self.uid, self.latest,
                          "draft" if self.preview else "final", text)


class _Session:
    def __init__(self, owner, source, reader, writer):
        self.scope, self.settings = owner.scope, owner.settings
        self.source, self.reader, self.writer = source, reader, writer
        self.threshold = 320 * 32768 ** 2 * 10 ** (self.settings.voice_dbfs / 10)
        self.incoming = self.response = self.last_seq = None
        self.sentence = None
        self.eof = False
        self.pending = deque()

    async def send(self, op, **fields):
        data = json.dumps(dict(uid=self.uid, op=op, **fields)).encode() + b"\n"
        self.writer.write(data)
        await asyncio.wait_for(self.writer.drain(), self.settings.write_timeout)

    async def receive(self):
        line = await self.reader.readline()
        if not line.endswith(b"\n"):
            raise ConnectionError("incomplete ASR response")
        event = json.loads(line)
        if not isinstance(event, dict) or event.get("uid") != self.uid:
            raise ConnectionError("unexpected ASR response")
        kind = event.get("kind")
        if kind in ("error", "partial_error"):
            raise ConnectionError("ASR gateway failed")
        if kind not in ("ready", "speech_start", "partial", "candidate", "final", "no_speech"):
            raise ConnectionError("unexpected ASR response")
        return event

    async def handshake(self):
        await self.send("start", mode="auto")
        ready = await asyncio.wait_for(self.receive(), self.settings.ready_timeout)
        if ready["kind"] != "ready":
            raise ConnectionError("missing ASR ready")

    async def fill(self):
        """Read one packet, allowing a terminal receipt to win without cancelling the read."""
        if self.pending or self.eof:
            return
        if self.incoming is None:
            self.incoming = asyncio.create_task(anext(self.source, None))
        tasks = [self.incoming]
        if self.response is not None:
            tasks.append(self.response)
        done, _ = await asyncio.wait(tasks, timeout=self.settings.idle_timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
        if not done:
            raise TimeoutError("speech stream stalled")
        if self.response in done:
            # Keep a simultaneously completed capture (or its error) for the
            # next fill. First settle the response to audio already delivered.
            return
        if self.incoming in done:
            packet = self.incoming.result()
            self.incoming = None
            if packet is None:
                self.eof = True
                return
            if (not isinstance(packet, Audio) or packet.scope != self.scope
                    or type(packet.seq) is not int or packet.seq < 0
                    or self.last_seq is not None and packet.seq <= self.last_seq
                    or type(packet.duration_ns) is not int or packet.duration_ns != 20_000_000
                    or type(packet.data) is not bytes or len(packet.data) != _PCM.size):
                raise ValueError("expected authorized 20ms mono PCM16LE packets in sequence")
            # A clock error alone doesn't prove speech was lost. Data and
            # position breaks can occur even with consecutive packet numbers.
            gap = self.last_seq is not None and (
                packet.seq > self.last_seq + 1 or bool(packet.discontinuity & 3))
            self.last_seq = packet.seq
            self.pending.append((packet.data, gap, packet.seq))

    async def events(self, status=None):
        cfg = self.settings
        reported = False
        loop = asyncio.get_running_loop()
        stalled = False
        while True:
            self.uid = token_hex(12)
            if self.sentence is None:
                self.sentence = _Utterance(self.scope, self.uid, cfg)
            await self.handshake()
            if status and not reported:
                status("ready")
                reported = True
            sent = []
            last_voice = 0
            deadline = None
            rolling = False
            self.response = asyncio.create_task(self.receive())
            while True:
                if deadline is None and not self.response.done():
                    silent = last_voice > 0 and len(sent) - last_voice >= cfg.quiet_packets
                    if silent or len(sent) == cfg.window or self.eof and not self.pending:
                        rolling = not silent and len(sent) == cfg.window
                        await self.send("end")
                        deadline = loop.time() + cfg.final_timeout
                    elif self.pending:
                        pcm, gap, source_seq = self.pending.popleft()
                        sent.append((pcm, gap, source_seq))
                        voiced = sum(x * x for x in _PCM.unpack(pcm)) > self.threshold
                        if voiced:
                            last_voice = len(sent)
                        damaged = self.sentence.damaged
                        retract = self.sentence.observe(voiced, gap)
                        if status and self.sentence.damaged and not damaged:
                            status("incomplete")
                        if retract:
                            yield retract
                        await self.send("audio", seq=len(sent), pcm=b64encode(pcm).decode("ascii"))
                        continue
                    else:
                        await self.fill()
                        continue
                async with asyncio.timeout_at(deadline):
                    event = await self.response
                self.response = None
                kind = event["kind"]
                if kind == "speech_start":
                    # The device has detected speech, but has not decoded any words.
                    if status:
                        status("listening")
                    self.sentence.active = True
                    self.response = asyncio.create_task(self.receive())
                    continue
                if kind == "ready":
                    raise ConnectionError("unexpected ASR ready")
                if kind in ("final", "no_speech"):
                    consumed = event.get("seq")
                    if type(consumed) is not int or not 0 <= consumed <= len(sent):
                        raise ValueError("invalid consumed speech prefix")
                    # A worker can close an empty/no-speech window. Never spin
                    # on the same unconsumed packet across successive starts.
                    no_progress = consumed == 0 and bool(sent or self.pending)
                    if no_progress and stalled:
                        raise ConnectionError("ASR repeatedly consumed no pending audio")
                    stalled = no_progress
                    voice = event.get("voice", 0)
                    carry = (rolling and consumed == cfg.window and kind == "final"
                             and type(voice) is int and 0 < voice <= consumed
                             and consumed - voice < cfg.quiet_packets)
                    if carry and not cfg.overlap:
                        # Without replay context a new window needs actual input.
                        # EOF here makes this already-confirmed result terminal.
                        await self.fill()
                        carry = bool(self.pending)
                    output = self.sentence.result(event, carry)
                    # Only intentional acoustic context is replayed on rollover.
                    # Other terminals return exclusively the unconsumed suffix.
                    if carry:
                        overlap = sent[consumed - cfg.overlap:]
                        self.pending.extendleft((pcm, False, seq) for pcm, _, seq in reversed(overlap))
                    else:
                        self.pending.extendleft(reversed(sent[consumed:]))
                    if not carry:
                        self.sentence = None
                    if output:
                        yield output
                    break
                self.response = asyncio.create_task(self.receive())
                output = self.sentence.result(event)
                if output:
                    yield output
            await self.fill()
            if self.eof and not self.pending:
                return

    async def close(self):
        tasks = [t for t in (self.incoming, self.response) if t is not None]
        for task in tasks:
            task.cancel()
        self.writer.close()
        await asyncio.gather(*tasks, return_exceptions=True)
        with suppress(OSError, TimeoutError):
            await asyncio.wait_for(self.writer.wait_closed(), self.settings.close_timeout)


class SocketRecognizer:
    """Pass a configured Unix socket path or a zero-argument async connection factory."""

    def __init__(self, scope: Scope, *, path: str | None = None, connect: Connect | None = None,
                 settings: SpeechSettings = SpeechSettings()):
        if (path is None) == (connect is None):
            raise ValueError("provide exactly one ASR endpoint")
        if path is not None and (not isinstance(path, str) or not path.strip() or "\0" in path):
            raise ValueError("invalid ASR socket path")
        if connect is not None and not callable(connect):
            raise ValueError("invalid ASR connection factory")
        self.scope, self.settings = scope, settings
        self.connect = connect if connect is not None else lambda: asyncio.open_unix_connection(path)

    async def probe(self):
        """Verify the gateway protocol without submitting any audio for recognition."""
        reader, writer = await asyncio.wait_for(self.connect(), self.settings.connect_timeout)
        session = _Session(self, None, reader, writer)
        session.uid = token_hex(12)
        try:
            await session.handshake()
            await session.send("cancel")
        finally:
            await session.close()

    async def recognize(self, audio: AsyncIterator[Audio], *, status=None) -> AsyncIterator[Transcript]:
        reader, writer = await asyncio.wait_for(self.connect(), self.settings.connect_timeout)
        session = _Session(self, audio, reader, writer)
        try:
            try:
                async with aclosing(session.events(status)) as events:
                    async for event in events:
                        yield event
            finally:
                await session.close()
        except Exception:
            if session.sentence and (withdrawal := session.sentence.withdraw()):
                yield withdrawal
            raise
