"""Opt-in Linux process smoke test. No model, desktop grant or microphone required."""
from contextlib import AsyncExitStack
from dataclasses import replace
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import unittest

from deployment.engine import options
from inference.ipc import Resident
from inference.models import Model
from skydivelight.cli import config, parser
from tests.engine.resident_fixture import Fixture


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def models(reader, writer):
    try:
        request = await reader.readuntil(b"\r\n\r\n")
        if request.startswith(b"GET /v1/models "):
            data = b'{"data":[{"id":"speech"}]}'
            writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n"
                         b"Content-Length: %d\r\n\r\n" % len(data) + data)
            await writer.drain()
    finally:
        writer.close()


async def stop(process):
    if process.returncode is None:
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 5.)
    except TimeoutError:
        process.kill()
        await process.wait()


@unittest.skipUnless(sys.platform == "linux" and all(os.environ.get(key) for key in
                     ("SKYDIVELIGHT_TEST_ASR", "SKYDIVELIGHT_TEST_CODEX", "SKYDIVELIGHT_RTC_LIBRARY")),
                     "set ASR gateway executable, test Codex and RTC library to opt in")
class Processes(unittest.IsolatedAsyncioTestCase):
    async def command(self, *argv, ready=None):
        process = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.STDOUT)
        self.stack.push_async_callback(stop, process)
        async with asyncio.timeout(15):
            if ready:
                lines = []
                while line := await process.stdout.readline():
                    lines.append(line)
                    if line.startswith(ready):
                        return
                self.fail(b"".join(lines).decode())
            out, _ = await process.communicate()
            self.assertEqual(process.returncode, 0, out.decode())
            return json.loads(out)

    async def resident(self, model):
        port = free_port()
        args = parser().parse_args(["serve", "synthetic", "--model", model.name, "--port", str(port)])
        opts = options(config(args))
        mock = Fixture(model)
        mock.capabilities = replace(mock.capabilities, interrupt_public_output=True)
        resident = Resident(mock, version=opts["version"], lease=opts["lease"])
        self.stack.push_async_callback(resident.close)
        await self.stack.enter_async_context(opts["network"].listen(resident.accept_network))
        return f"127.0.0.1:{port}"

    async def test_foreground_background_speech_and_client(self):
        from unittest.mock import patch
        executable = [sys.executable, "-B", "-m", "skydivelight"]
        rtc = os.environ["SKYDIVELIGHT_RTC_LIBRARY"]
        with TemporaryDirectory() as folder, patch.dict(os.environ, SKYDIVELIGHT_HOME=folder):
            async with AsyncExitStack() as self.stack:
                uds = Path(folder) / "mock.sock"
                await self.stack.enter_async_context(await asyncio.start_unix_server(models, uds))
                speech = free_port()
                await self.command(os.environ["SKYDIVELIGHT_TEST_ASR"], "asr", "--port", str(speech),
                                   "--upstream", str(uds), ready=b"ready speech")
                for model in Model:
                    front, back = await self.resident(model), await self.resident(model)
                    port = free_port()
                    await self.command(*executable, "harness", "--model", model.name,
                                       "--codex", os.environ["SKYDIVELIGHT_TEST_CODEX"], "--rtc-library", rtc,
                                       "--port", str(port), "--engine", front, "--background", back,
                                       "--asr", f"127.0.0.1:{speech}", ready=b"ready server")
                    report = await self.command(*executable, "doctor", "client", "--online",
                                                "--headless", "--rtc-library", rtc,
                                                "--server", f"127.0.0.1:{port}", "--model", model.name)
                    self.assertEqual(report["model"], model.name)
