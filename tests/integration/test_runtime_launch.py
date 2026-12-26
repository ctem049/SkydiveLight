"""Linux launch plumbing and optional speech diagnostics, without GPUs or user media."""
import asyncio
from contextlib import closing
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from deployment.doctor import speech_status
from server.actions import ActionOptions
from server.actions.desktop import Desktop
from server.harness.guidance import instruction_for
from server.speech.asr import SpeechSettings
from server.speech.gateway import stream
from shared.events import Grant, Scope
from tools.launch_runtime import memory_fraction, runtime_env, speech_socket, start_asr


class Options(unittest.TestCase):
    def test_fraction(self):
        self.assertEqual(memory_fraction("0.5"), 0.5)
        self.assertEqual(memory_fraction(1), 1)
        for invalid in (0, -1, 1.1, True, None, "inf", "NaN", "x"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                memory_fraction(invalid)

    def test_one_time_caption(self):
        scope = Scope("synthetic", 1)
        grant = Grant(scope, video=True, audio=True, input=False, overlay=True)
        desktop = Desktop(scope, options=ActionOptions(model_captions=False))
        for language in ("en", "zh"):
            regular = instruction_for(grant, desktop, language)
            self.assertNotIn("Repeat when asked", regular)
            for mode in (dict(voice_start=True), dict(continuous_task=True)):
                text = instruction_for(grant, desktop, language, **mode)
                self.assertIn("Repeat when asked", text)
                self.assertIn("unchanged final transcript", text)
                self.assertIn("[TASK=DONE]", regular)
                self.assertEqual("[TASK=DONE]" in text, "continuous_task" not in mode)


@unittest.skipUnless(sys.platform == "linux", "Linux deployment")
class Launch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.sock = self.home / "asr-http.sock"
        self.exe = self.home / "bin/vllm"
        self.exe.parent.mkdir()
        (self.home / "pyvenv.cfg").touch()
        self.exe.touch(mode=0o700)

    def test_wheel_and_driver_for_linking_without_mutating_parent(self):
        wheel = self.home / "lib/python3.12/site-packages/nvidia/cu13"
        for name in ("bin/nvcc", "include/cuda_runtime.h", "lib/libcudart.so.13"):
            path = wheel / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o700)
        (self.home / "libcuda.so").touch()
        before = dict(PATH="/absent", LD_LIBRARY_PATH=str(self.home), LIBRARY_PATH="/old")
        env = runtime_env(self.exe, before)
        self.assertEqual(env["CUDA_HOME"], str(wheel))
        self.assertEqual(env, runtime_env(self.exe, before))
        self.assertEqual(before["LIBRARY_PATH"], "/old")
        original, link, lib, driver = env["LIBRARY_PATH"].split(":")
        self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[0], str(self.home))
        self.assertEqual((Path(link) / "libcudart.so").resolve(), wheel / "lib/libcudart.so.13")
        self.assertEqual([lib, driver, original], [str(wheel / "lib"), str(self.home), "/old"])
        self.assertFalse((wheel / "lib/libcudart.so").exists())
        explicit = self.home / "chosen"
        (explicit / "bin").mkdir(parents=True)
        (explicit / "bin/nvcc").touch(mode=0o700)
        chosen = runtime_env(self.exe, dict(before, CUDA_HOME=str(explicit)))
        self.assertEqual(chosen["CUDA_HOME"], str(explicit))
        self.assertNotIn(str(wheel), chosen["PATH"])

    def test_missing_toolkit_preserves_explicit_settings(self):
        before = {"CUDA_HOME": str(self.home / "missing"), "LIBRARY_PATH": "/existing"}
        result = runtime_env(self.exe, before)
        self.assertEqual(result["CUDA_HOME"], before["CUDA_HOME"])
        self.assertEqual(result["LIBRARY_PATH"], before["LIBRARY_PATH"])
        self.assertFalse((self.home / ".skydivelight-links").exists())

    def test_cleanup_then_restart_and_second_launcher(self):
        with closing(socket.socket(socket.AF_UNIX)) as old:
            old.bind(str(self.sock))
        with speech_socket(self.sock):
            self.assertFalse(self.sock.exists())
            with self.assertRaises(ValueError), speech_socket(self.sock):
                self.fail("two owners")
        with patch("tools.launch_runtime.os.execve") as execute:
            for utilization in (None, 0.4):
                start_asr(self.exe, "model", self.sock, {"PATH": "/absent"}, utilization=utilization)
                _, args, _ = execute.call_args.args
                self.assertEqual(args[args.index("--uds") + 1], str(self.sock))
                self.assertEqual("--gpu-memory-utilization" in args, utilization is not None)
                if utilization:
                    self.assertEqual(args[-1], str(utilization))

    def test_preserve_bound_and_listening(self):
        with closing(socket.socket(socket.AF_UNIX)) as owner:
            owner.bind(str(self.sock))
            for listening in (False, True):
                if listening:
                    owner.listen()
                with self.assertRaises(ValueError), speech_socket(self.sock):
                    self.fail("removed active listener")
                self.assertTrue(self.sock.is_socket())

    def test_preserve_unknown_endpoints(self):
        custom = self.home / "other.sock"
        with closing(socket.socket(socket.AF_UNIX)) as old:
            old.bind(str(custom))
        with self.assertRaises(ValueError), speech_socket(custom):
            self.fail("removed custom socket")
        self.assertTrue(custom.is_socket())
        self.sock.write_text("keep")
        with self.assertRaises(ValueError), speech_socket(self.sock):
            self.fail("removed file")
        alias = self.home / "alias"
        alias.symlink_to(self.sock)
        with self.assertRaises(ValueError), speech_socket(alias):
            self.fail("removed symlink")
        self.assertEqual(alias.read_text(), "keep")
        self.home.chmod(0o755)
        with self.assertRaises(ValueError), speech_socket(self.home / "other"):
            self.fail("accepted nonprivate directory")


@unittest.skipUnless(sys.platform == "linux", "Linux Unix socket")
class Voice(unittest.IsolatedAsyncioTestCase):
    async def test_offline_online_and_stale(self):
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "speech.sock")
            policy = dict(asr_socket=path, asr_en_socket=path + ".en")
            self.assertEqual(await speech_status({}, True), {})
            self.assertEqual((await speech_status(policy, False))["default"], "missing_socket")
            decode = AsyncMock()
            done = asyncio.Event()

            async def gateway(reader, writer):
                try:
                    await stream(reader, writer, decode, SpeechSettings(), 5)
                finally:
                    writer.close()
                    done.set()

            async with await asyncio.start_unix_server(gateway, path=path):
                self.assertEqual((await speech_status(policy, False))["default"], "socket_present")
                self.assertFalse(done.is_set())
                self.assertEqual(await speech_status(policy, True),
                                 {"default": "gateway_ready", "en": "missing_socket"})
                await asyncio.wait_for(done.wait(), 1)
                decode.assert_not_called()
            with closing(socket.socket(socket.AF_UNIX)) as old:
                old.bind(path + ".en")
            self.assertEqual((await speech_status(policy, True))["en"], "unavailable")

    async def test_bad_gateway_does_not_count_as_ready(self):
        async def reject(reader, writer):
            await reader.readline()
            writer.write(b'{"kind":"ready","uid":"wrong"}\n')
            await writer.drain()
            writer.close()

        async with await asyncio.start_server(reject, "127.0.0.1", 0) as server:
            target = server.sockets[0].getsockname()
            endpoint = AsyncMock()

            async def connect():
                return await asyncio.open_connection(*target)

            endpoint.open.side_effect = connect
            policy = dict(recognizer=endpoint)
            self.assertEqual(await speech_status(policy, False), {"default": "configured"})
            endpoint.open.assert_not_called()
            self.assertEqual(await speech_status(policy, True), {"default": "unavailable"})
