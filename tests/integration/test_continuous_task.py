"""Exercise both task policies with scripted public events and no personal devices."""
from contextlib import asynccontextmanager
from dataclasses import replace
from tempfile import TemporaryDirectory
import os
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock

from client.app.macos.choices import restore_preferences
from client.app.preferences import ProfileSettings
from deployment.profiles import Profiles
from inference.api import Sampling
from inference.models import Model
from server.harness.segment import FOLLOWUP
from shared.events import Action, Control
from shared.protocol.failures import HandshakeRejected
from shared.wire import decode, encode
from tests.integration.test_deployment import SETTINGS, assemble
from tests.integration.test_preferences import OFFER
from tests.rtc.credentials import contexts
from transport import Connection, RtcConfig, listen
from tests.server.fakes import MockEngine, observe, words
from tests.server.test_live import EXTENDED, Run, until
from transport import signaling as sig


class ContinuousDesktop(IsolatedAsyncioTestCase):
    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY"), "local RTC runtime")
    async def test_old_catalog_is_hidden_and_new_grant_preserves_flag(self):
        from tests.integration.test_preferences import CATALOG
        catalog = replace(CATALOG, editable=CATALOG.editable + ("continuous_task",))
        client, server, identity, _ = contexts(self)
        server.set_alpn_protocols(list(sig.SINGLE_PROTOCOLS))
        config = RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1", timeout=6)
        async def inspect(cert):
            self.assertEqual(cert, identity)
            return catalog
        listener = await listen(host="127.0.0.1", port=0, tls=server, config=config, inspect=inspect,
                                authorize=lambda cert, offer: cert == identity)
        self.addAsyncCleanup(listener.close)
        for protocol in ("skydivelight-desktop-catalog/8", sig.TASK_ALPN):
            client.set_alpn_protocols([protocol])
            link = Connection(host="127.0.0.1", port=listener.port, tls=client,
                              server_hostname="localhost", config=config)
            self.addAsyncCleanup(link.close)
            if protocol != sig.TASK_ALPN:
                with self.assertRaisesRegex(ValueError, "desktop protocol"):
                    await link.inspect(warm=True)
                self.assertFalse(listener._epochs)
            else:
                seen = await link.inspect(warm=True)
                self.assertIn("continuous_task", seen.editable)
                grant = replace(OFFER, preferences=replace(seen.defaults, continuous_task=True))
                conn = await link.connect(grant)
                self.addAsyncCleanup(conn.close)
                received, peer = await listener.accept()
                self.addAsyncCleanup(peer.close)
                self.assertEqual(received, grant)

    async def test_policy_is_optional_per_model_and_grant(self):
        for model in Model:
            engine = MockEngine(model.value)
            engine.defaults = Sampling(reset_on_frame=False)

            @asynccontextmanager
            async def connect(target):
                yield engine

            profiles = Profiles(dict(settings=replace(SETTINGS, model=model), foreground=1,
                                     background=None, scale="fixed"), dict(editable=["continuous_task"]),
                                {b"test"}, connector=connect)
            catalog = await profiles.probe(b"test")
            default = catalog.defaults
            self.assertFalse(default.continuous_task)
            self.assertNotIn(b"continuous_task", encode(replace(OFFER, preferences=default)))
            for bad in ("false", 1, None):
                with self.assertRaises(ValueError):
                    replace(default, continuous_task=bad)
            on = replace(default, continuous_task=True)
            with self.assertRaises(PermissionError):
                replace(catalog, editable=()).check(on)
            offer = replace(OFFER, preferences=on)
            self.assertEqual(offer, decode(encode(offer)))
            self.assertEqual(offer.preferences, on)
            for choice in (on, default):
                selected = profiles.resolve(replace(OFFER, preferences=choice))["settings"]
                h = assemble(selected).harness
                self.assertEqual(h.continuous_task, choice.continuous_task)
                self.assertEqual("[TASK=DONE]" in h.memory.instruction, not choice.continuous_task)
                self.assertIn("Until the user speaks", h.memory.instruction)
            with TemporaryDirectory() as root:
                prefs = ProfileSettings(None, root, "en")
                prefs.load(catalog)
                prefs.save(continuous_task=True)
                old = replace(catalog, editable=())
                prefs.load(old)
                self.assertFalse(prefs.selected.continuous_task)
                prefs.load(catalog)
                self.assertTrue(prefs.selected.continuous_task)
                prefs.save(continuous_task=False)
                prefs.load(catalog)
                self.assertFalse(prefs.selected.continuous_task)
            self.assertFalse(restore_preferences(catalog, {"settings": {"continuous_task": True}}).continuous_task)

    async def test_report_and_old_markers_keep_cli_history_and_next_action(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, continuous_task=True, options=replace(EXTENDED, model_captions=False))
            current = await run.start(10, words(1, "continue", "final"))
            agent = run.h.agent
            agent.bridge.ticket = AsyncMock()
            agent.bridge.finish = AsyncMock()
            for seq, text in enumerate(("Stage complete", "Next level\n[TASK=DONE]",
                                        "[TASK=FAIL]", "[TASK=INFEASIBLE]"), 11):
                current.content(0, text)
                current.end()
                current = await run.start(seq)
                self.assertEqual(current.mode, "resume")
                self.assertNotIn(FOLLOWUP, current.messages[0])
                self.assertNotIn("missing tool", current.messages[0])
                self.assertIs(run.h.agent, agent)
                self.assertFalse(run.h.terminals)
                self.assertTrue(run.h.commands.empty())
            agent.bridge.finish.assert_not_awaited()
            agent.bridge.ticket.assert_not_awaited()
            current.emit(0)
            self.assertIsInstance(await run.command(), Action)
            current.end()
            nxt = await run.start(15, words(1, "stop", "final", uid="new-command"))
            self.assertIn("stop", nxt.messages[0])
            self.assertEqual(len(run.session.received), 1)
            nxt.emit(0, name="wait_for_observation", args="{}")
            nxt.end()
            await until(lambda: len(run.h.results) == 6)
            self.assertTrue(run.h.commands.empty())
            await run.h.control(Control(run.h.grant.scope, 1, "revoke"))
            await run.close()

    async def test_blank_truncated_or_superseded_reply_keeps_recovery(self):
        for kind in ("blank", "length", "superseded"):
            run = Run(self, continuous_task=True)
            current = await run.start()
            current.content(0, "  " if kind == "blank" else "phase done")
            if kind == "superseded":
                run.source.send(observe(11))
                await current.added.get()
                current.settle()
            current.end(reason="length" if kind == "length" else "stop")
            await until(lambda: bool(run.h.next_note))
            self.assertIn("missing tool call or response", run.h.next_note)
            self.assertNotIn("task status", run.h.next_note)

    async def test_default_keeps_segment_boundary_and_standby(self):
        run = Run(self)
        current = await run.start()
        previous = run.h.agent
        current.content(0, "Done\n[TASK=DONE]")
        current.end()
        nxt = await run.start(11)
        self.assertIsNot(run.h.agent, previous)
        self.assertEqual(run.h.terminals[0].status, "DONE")
        self.assertIn(FOLLOWUP, nxt.messages[0])
