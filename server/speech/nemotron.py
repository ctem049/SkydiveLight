"""Cache-aware English RNNT. Neither the Harness nor the client imports torch."""
import asyncio
from copy import copy
from functools import partial
import re
from queue import Queue
from threading import Event

from .gateway import Sentence, _BLOCK


class Replay:
    """One socket's immediately preceding acoustic tail. Never shared between peers."""

    def __init__(self):
        self.tail = None

    def take(self):
        tail, self.tail = self.tail, None
        return tail


def sentence_factory():
    return partial(StreamingSentence, replay=Replay())


def confirmed_overlap(previous, recognized):
    """Only remove a phrase heard in isolation AND identical at both window edges."""
    phrase = recognized.strip(" .,!?:;").lower()
    if not re.fullmatch(r"[a-z']+(?: [a-z']+){1,3}", phrase):
        return ""
    if not (" " + previous.rstrip(" .,!?:;").lower()).endswith(" " + phrase):
        return ""
    return phrase


class StreamingSentence(Sentence):
    """The sender owns silence/end. Only an explicit end may confirm a transcript."""

    def __init__(self, *args, replay=None):
        super().__init__(*args)
        self.replay = replay or Replay()
        self.previous = self.replay.take()
        self.phrase = ""
        self.pending = Queue()
        self.cancelled = Event()
        self.cursor = 0

    def add(self, seq, block):
        super().add(seq, block)
        # Supply the acoustic tail continuously. Waiting for end() here would
        # leave several chunks queued behind the sender's silence timeout.
        if self.task and not self.done and not self.ending and self.cursor < len(self.pcm):
            self._request()

    def _request(self):
        # Sentence.add limits each window to max_packets. Send each sample once.
        self.requested = self.voice
        if self.cursor < len(self.pcm):
            self.pending.put(bytes(self.pcm[self.cursor:]))
            self.cursor = len(self.pcm)
        if self.ending:
            self.pending.put(None)
        if self.task is None:
            self.task = asyncio.create_task(self._decode())

    def _incoming(self):
        while (block := self.pending.get()) is not None and not self.cancelled.is_set():
            yield block

    def _chunks(self):
        incoming = self._incoming()
        if self.previous:
            tail, text = self.previous
            self.previous = None
            head = bytearray()
            for block in incoming:
                head.extend(block)
                if len(head) >= len(tail):
                    break
            # Use a separate decoder only on byte-identical rollover context.
            # A normal repeated command has new samples, even if the words match.
            if head.startswith(tail) and not self.cancelled.is_set():
                try:
                    heard = self.decode(iter([tail]), lambda _: None)
                except Exception:
                    heard = ""  # Keep all words if auxiliary recognition failed.
                self.phrase = confirmed_overlap(text, heard)
            if head:
                yield bytes(head)
        yield from incoming

    def _fresh(self, text, *, partial=False):
        if self.phrase:
            if partial and self.phrase.startswith(text.lower()):
                return ""
            if text.lower().startswith(self.phrase + " "):
                return text[len(self.phrase):].lstrip()
        return text

    def _preview(self, text):
        text = self._fresh(text, partial=True)
        if not self.done and text and "\ufffd" not in text:
            self.revision += 1
            self.report("partial", text=text)

    async def _decode(self):
        loop = asyncio.get_running_loop()
        try:
            text = await asyncio.to_thread(self.decode, self._chunks(),
                                           lambda value: loop.call_soon_threadsafe(self._preview, value))
            if not self.ending or self.cancelled.is_set():
                raise ValueError("early decoder exit")
        except Exception as exc:
            self.finish("error", reason=type(exc).__name__)
        else:
            self.confirmed = self._fresh(text)
            cfg = self.settings
            if (text and self.seq == cfg.window and cfg.overlap and
                    self.seq - self.voice < cfg.quiet_packets):
                self.replay.tail = (bytes(self.pcm[-cfg.overlap * _BLOCK.size:]), text[-128:])
            self._confirm()

    async def close(self):
        self.done = True
        self.cancelled.set()
        self.pending.put(None)
        if self.task:
            await asyncio.shield(self.task)


def english_decoder(directory, lookahead=3):
    import numpy as np
    import torch
    from transformers import AutoProcessor, Nemotron3_5AsrForRNNT

    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    processor.set_num_lookahead_tokens(lookahead)
    model = Nemotron3_5AsrForRNNT.from_pretrained(
        directory, local_files_only=True, dtype=torch.bfloat16).eval()
    prompt = processor(np.zeros(8000, dtype=np.float32), sampling_rate=16000,
                       language="en", return_tensors="pt")["prompt_ids"]
    extractor = processor.feature_extractor

    def features(blocks):
        first = True
        buf = bytearray()
        eof = False
        while True:
            frames = (processor.num_mel_frames_first_audio_chunk if first
                      else processor.num_mel_frames_per_audio_chunk)
            samples = (processor.num_samples_first_audio_chunk if first
                       else processor.num_samples_per_audio_chunk)
            while len(buf) < samples * 2 and not eof:
                block = next(blocks, None)
                if block is None:
                    eof = True
                else:
                    buf.extend(block)
            if not buf:
                return
            pcm = bytes(buf[:samples * 2]).ljust(samples * 2, b"\0")
            audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            batch = processor(audio, sampling_rate=16000, language="en", return_tensors="pt",
                              is_streaming=True, is_first_audio_chunk=first)
            # The centred first FFT can return an extra frame. Keep the exact
            # right context requested by generate and overlap the next FFT window.
            yield batch["input_features"][:, :frames]
            advance = frames * extractor.hop_length - (extractor.win_length // 2 if first else 0)
            del buf[:advance * 2]
            first = False

    def decode(blocks, preview):
        class Tokens:
            def __init__(self):
                self.ids, self.previous = [], ""

            def put(self, value):
                self.ids.extend(value.flatten().tolist())
                text = processor.decode(self.ids, skip_special_tokens=True).strip()
                if text and text != self.previous and "\ufffd" not in text:
                    self.previous = text
                    preview(text)

            def end(self):
                pass

        # Transformers temporarily installs per-generate prompt and cache
        # attributes on the outer module. Share only the read-only submodules.
        session = copy(model)
        tokens = Tokens()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            result = session.generate(input_features=features(blocks), prompt_ids=prompt,
                                      num_lookahead_tokens=lookahead, streamer=tokens,
                                      max_new_tokens=1024)
        if len(tokens.ids) >= 1024:
            raise ValueError("recognition truncated")
        return processor.decode(result.sequences[0], skip_special_tokens=True).strip()

    return decode
