"""Verify the actual Finder executable on loopback. No personal trust store or media."""
import asyncio
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from client.platform.macos import bridge
from deployment.config import load
from deployment.macos.connection import ConnectionManager
from deployment.macos.skydivelight import read_config
from deployment.server import desktop_listener
from tests.macos.test_session import CATALOG
from transport import listen

APP = os.getenv("SKYDIVELIGHT_TEST_MAC_APP")


class NativeContract(unittest.TestCase):
    def test_bridge_binds_all_swift_exports(self):
        root = Path(bridge.__file__).parent / "native"
        exports = {name for path in root.glob("*.swift")
                   for name in re.findall(r'@_cdecl\("([^"]+)"\)', path.read_text(encoding="utf8"))}
        loaded = {name: Mock() for name in exports}
        bridge.native.cache_clear()
        self.addCleanup(bridge.native.cache_clear)
        with patch.object(sys, "platform", "darwin"), patch.object(bridge.c, "CDLL") as library:
            library.return_value = Mock(spec=list(exports), **loaded)
            bridge.native()
        library.assert_called_once_with(str(bridge.library_path("skydivelight_native.dylib")))
        self.assertEqual(len(loaded), 14)
        for name, function in loaded.items():
            self.assertTrue(name.startswith("skydivelight_"))
            self.assertIsInstance(function.argtypes, list, name)


@unittest.skipUnless(sys.platform == "darwin" and APP, "set SKYDIVELIGHT_TEST_MAC_APP to the test bundle")
class Frozen(unittest.IsolatedAsyncioTestCase):
    async def test_self_check_and_pinned_preflight(self):
        exe = Path(APP).resolve() / "Contents/MacOS/skydivelight"
        root = Path(self.enterContext(TemporaryDirectory()))
        proc = await asyncio.create_subprocess_exec(exe, "--self-check", cwd=root, stdout=asyncio.subprocess.PIPE)
        out, _ = await asyncio.wait_for(proc.communicate(), 12)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out)["opus_samples"], 960)

        client = root/"client.toml"
        server = root/"server.toml"
        header = '[network]\nurl="skydivelight://127.0.0.1:7443"\n[rtc]\nbind_address="127.0.0.1"\n'
        server.write_text(header + 'library="unused"\n[server]\n')
        cfg = load(server)
        clients, options = desktop_listener(cfg, cfg["server"])

        async def probe(peer):
            self.assertIn(peer, clients)
            return CATALOG

        listener = await listen(**(options | dict(port=0)), permitted=clients, authorize=lambda *_: False,
                                inspect=probe)
        self.addAsyncCleanup(listener.close)
        client.write_text(header.replace(":7443", f":{listener.port}") +
                          '[client]\nplatform="macos"\naction_protocol="short_js"\n')
        cfg = read_config(client)
        manager = ConnectionManager(cfg)
        self.addAsyncCleanup(manager.close)
        self.assertEqual(await manager.inspect(None, "short_js"), CATALOG)
        self.assertIsNotNone(manager.checked_peer)
