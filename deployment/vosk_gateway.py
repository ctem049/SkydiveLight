"""Optional local, incremental Vosk recognizer for the desktop speech protocol."""

import argparse
import asyncio
import ctypes as c
import json
import os
from pathlib import Path

from server.speech.asr import SpeechSettings
from server.speech.gateway import Sentence
from .speech_gateway import serve_local


class OnlineSentence(Sentence):
    """One serialized native decoder per voiced window. Only end() commits text."""

    def __init__(self, uid, factory, emit, settings, partial_blocks, silent_blocks=100):
        super().__init__(uid, factory, emit, settings, partial_blocks, silent_blocks)
        self.decoder = None
        self.native_call = None
        self.cursor = 0

    def _request(self):
        # Do not finalize on a short pause. The sender owns the endpoint.
        if not self.ending and self.seq - self.requested < self.partial_blocks:
            return
        self.requested = self.seq
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self._decode())

    def _feed(self, data, final):
        if self.decoder is None:
            self.decoder = self.decode()
        return self.decoder.feed(data, final)

    async def _decode(self):
        try:
            while not self.done:
                final, end = self.ending, len(self.pcm)
                if not final and end == self.cursor:
                    return
                data = bytes(self.pcm[self.cursor:end])
                self.native_call = asyncio.get_running_loop().run_in_executor(
                    None, self._feed, data, final)
                result = await asyncio.shield(self.native_call)
                self.cursor = end
                if final:
                    self.confirmed = result
                    self._confirm()
                    return
        except Exception as exc:
            self.finish("error", reason=type(exc).__name__)

    async def close(self):
        # Task cancellation does not stop a running C call. Tie native cleanup
        # to the executor result even if the connection and reader both stop.
        self.done = True
        try:
            if self.task:
                await asyncio.shield(self.task)
        finally:
            if self.native_call and not self.native_call.done():
                self.native_call.add_done_callback(self._release)
            else:
                self._release()

    def _release(self, result=None):
        if result is not None and not result.cancelled():
            result.exception()  # no remaining reader after cancellation
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None


class Decoder:
    def __init__(self, lib, model):
        self.lib = lib
        self.handle = lib.vosk_recognizer_new(model, 16000)
        if not self.handle:
            raise RuntimeError("Vosk recognizer unavailable")

    def feed(self, data, final):
        if data and self.lib.vosk_recognizer_accept_waveform(self.handle, data, len(data)) < 0:
            raise RuntimeError("Vosk audio rejected")
        if final:
            text = json.loads(self.lib.vosk_recognizer_final_result(self.handle))["text"]
            # The Chinese model inserts word boundaries. Keep English spaces.
            return "".join(ch for i, ch in enumerate(text) if not (
                ch == " " and 0 < i < len(text) - 1 and
                (not text[i - 1].isascii() or not text[i + 1].isascii()))).strip()

    def close(self):
        self.lib.vosk_recognizer_free(self.handle)


def model_factory(library, model):
    lib = c.CDLL(str(library.resolve(strict=True)))
    for name, result, *args in (
        ("model_new", c.c_void_p, c.c_char_p),
        ("recognizer_new", c.c_void_p, c.c_void_p, c.c_float),
        ("recognizer_accept_waveform", c.c_int, c.c_void_p, c.c_char_p, c.c_int),
        ("recognizer_final_result", c.c_char_p, c.c_void_p),
        ("recognizer_free", None, c.c_void_p),
    ):
        fn = getattr(lib, "vosk_" + name)
        fn.argtypes, fn.restype = args, result
    handle = lib.vosk_model_new(os.fsencode(model.resolve(strict=True)))
    if not handle:
        raise RuntimeError("Vosk model unavailable")
    return lambda: Decoder(lib, handle)


async def serve(path, factory, settings):
    await serve_local(path, factory, settings, lambda: OnlineSentence, partial_blocks=8, connections=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="Unix socket path, tcp://host:port or tls://host:port")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voice-dbfs", type=float, default=SpeechSettings().voice_dbfs)
    args = parser.parse_args()
    os.umask(0o077)
    asyncio.run(serve(args.listen, model_factory(args.library, args.model),
                      SpeechSettings(voice_dbfs=args.voice_dbfs)))
