"""Private test process. The CLI and Harness communicate through the real IPC protocol."""
import asyncio
import json
import os
from pathlib import Path
import sys

from inference.ipc import Resident
from inference.models import Model
from inference.vllm_backend.engine import VLLM
from tests.integration.model_stream import transport


async def main():
    model = Model[sys.argv[1]]
    async with transport(model, timeout=60) as tokens:
        tokens.click = "".join(tokens.desktop("move(10,20)"))
        stream = sys.argv[3] == "stream"
        if sys.argv[3] == "format_error":
            from tests.engine.public_fixtures import wire
            unknown = "".join(wire(model, name="unknown_tool"))
            tokens.send("</think>" + unknown, "eos", "</think>" + tokens.click, "eos")
        elif sys.argv[3] == "published_error":
            # A separate packet makes the good calls public before the parser rejects the suffix.
            bad = tokens.click.replace("</parameter>", "</parameter>!", 1).replace(
                "</｜DSML｜ parameter>", "</｜DSML｜ parameter>!", 1)
            tokens.send("</think>" + tokens.click + tokens.wait_call(), bad, "eos",
                        "</think>" + tokens.wait_call(), "eos")
        elif stream:
            start, tail = tokens.desktop('type("你', '好")')
            tokens.send("</think>ready", "append", "cut", "</think>" + start)
        else:
            move = "</think>" + tokens.click
            summary = "</think>Continue the confirmed task, actions queued, no proof of success."
            tokens.send(move, "eos", move, "eos", summary, "eos", "</think>OK", "eos", move, "eos")

        async def wait_for_stop():
            if stream and await asyncio.to_thread(sys.stdin.readline):
                tokens.send(tail, "eos")
            await asyncio.to_thread(sys.stdin.readline)
        backend = VLLM(model, tokens, 2 if model is Model.QWEN else 1)
        service = Resident(backend, lease="synthetic", version="test")
        if sys.argv[2] == "loopback":
            listener = await asyncio.start_server(service.accept, "127.0.0.1", 0)
            async with listener:
                print(json.dumps([os.getpid(), listener.sockets[0].getsockname()[1]]), flush=True)
                await wait_for_stop()
                await service.close()
        else:
            async with service.listen(Path(sys.argv[2])):
                print(json.dumps([os.getpid(), 0]), flush=True)
                await wait_for_stop()


if __name__ == "__main__":
    asyncio.run(main())
