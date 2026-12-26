"""Run the optional English Nemotron 3.5 streaming recognizer on a private socket."""
import argparse
import asyncio
import os
from pathlib import Path

from server.speech.asr import SpeechSettings
from server.speech.nemotron import english_decoder, sentence_factory
from .speech_gateway import serve_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="Unix socket path, tcp://host:port or tls://host:port")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voice-dbfs", type=float, default=SpeechSettings().voice_dbfs)
    parser.add_argument("--connections", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("positive thread count required")
    asyncio.run(run(args))


async def run(args):
    import torch
    torch.set_num_threads(args.threads)
    if args.connections < 1:
        parser.error("positive connection limit required")
    os.umask(0o077)
    decode = english_decoder(args.model)
    # Warm up the actual streaming path before accepting connections.
    decode(iter([bytes(16000)]), lambda text: None)
    await serve_local(args.listen, decode, SpeechSettings(voice_dbfs=args.voice_dbfs),
                      sentence_factory, partial_blocks=1, connections=args.connections)


if __name__ == "__main__":
    main()
