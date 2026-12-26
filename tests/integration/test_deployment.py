"""Wiring the real composition root with synthetic media and no device access."""
import asyncio
from dataclasses import replace
from pathlib import Path
import tomllib
from typing import get_type_hints
import unittest
from unittest.mock import AsyncMock, patch

from deployment.server import server_options
from deployment.live import Endpoint, Settings, build
from inference.api import RGB, SessionOptions
from inference.models import Model
from server.actions import ActionOptions, Dispatcher
from server.codex.transport import CLI
from server.harness import Harness
from server.memory import Memory, PrefillMemory
from server.memory.continuous import ContinuousHistory
from server.memory.history import History
from server.observation.display import Display
from server.observation.live import Cadence
from server.runtime import Runtime
from server.runtime.live import LiveRuntime
from shared.events import Video
from tests.server.fakes import GRANT, MockEngine, frame


DISPLAY = Display(((0, 0, 512, 768),), scale="1/2")
SETTINGS = Settings(Model.QWEN, Cadence(1.5))
ENDPOINT = Endpoint(DISPLAY, SETTINGS.actions, True)


async def decode_rgb(packet):
    w, h = DISPLAY.grid
    return RGB(packet.frame.seq, w, h, bytes(w * h * 3))


def assemble(settings=SETTINGS, endpoint=ENDPOINT, *, engine=None, bg=None, grant=GRANT):
    return build(grant, settings, endpoint, foreground=engine or MockEngine(settings.model.value),
                 background=bg, decode=decode_rgb, cli=CLI())


class DeploymentTests(unittest.IsolatedAsyncioTestCase):
    async def test_peer_close_is_owned_once_across_setup_and_runtime(self):
        from deployment.server import serve_peer
        from tests.integration.test_preferences import OFFER
        from contextlib import asynccontextmanager
        from types import SimpleNamespace

        for failure in ("speech", "resident", "runtime", "cancel", "success"):
            peer = SimpleNamespace(close=AsyncMock())
            live = assemble()

            @asynccontextmanager
            async def connect(*args, **kwargs):
                if failure == "resident":
                    raise ConnectionError("unreachable")
                yield live

            async def run(*args):
                if failure == "cancel":
                    raise asyncio.CancelledError
                if failure == "runtime":
                    raise RuntimeError("failed on first event")

            with self.subTest(failure=failure), patch("deployment.resident.open_live", connect), \
                    patch.object(live.runtime, "_run", run):
                call = serve_peer(OFFER, peer, settings=SETTINGS, foreground=None, background=None,
                                  cli=CLI(), scale="fixed", speech=None if failure == "speech" else object())
                if failure == "success":
                    await call
                else:
                    error = {"speech": ValueError, "resident": ConnectionError, "runtime": RuntimeError,
                             "cancel": asyncio.CancelledError}[failure]
                    with self.assertRaises(error):
                        await call
                peer.close.assert_awaited_once_with()

    def test_server_rate_is_a_target_and_early_turns_do_not_wait_for_it(self):
        from server.observation.live import Schedule
        now = 0
        schedule = Schedule(Cadence(), clock=lambda: now)
        schedule.begin(None)
        self.assertEqual(schedule.window(None, active=True, speech_pending=True), (.5, 1_000_000_000))
        for _ in range(8):
            schedule.applied(None, now)
            schedule.finished()
            now += 50_000_000
            self.assertEqual(schedule.window(None, active=False, speech_pending=False), (0, None))
            schedule.begin(None)

    def test_server_rate_is_uncapped_and_read_only_on_the_wire(self):
        from tempfile import TemporaryDirectory
        from deployment.config import read_config
        from deployment.profiles import Profiles
        from inference.api import Sampling
        from server.runtime.policy import catalog
        from shared.wire import decode, encode

        with TemporaryDirectory() as directory:
            path = Path(directory) / "server.toml"
            text = ('[server]\nmodel="QWEN"\neditable=["language","thinking"]\n'
                    '[observation]\nhz=60.0\n'
                    '[foreground]\nsocket="model.sock"\nversion="synthetic"\nrank=0\nlease="test"\n'
                    '[cli]\nexecutable="codex"\n')
            path.write_text(text, encoding="utf8")
            cfg = read_config(path)
            self.assertEqual(path.read_text(encoding="utf8"), text)
        policy = cfg["server"]
        self.assertEqual(policy["editable"], ["language", "thinking"])
        for model in ("QWEN", "DEEPSEEK"):
            with self.subTest(model=model):
                policy["model"] = model
                opts = server_options(cfg)
                profiles = Profiles(opts, policy, (), connector=None)
                engine = MockEngine(opts["settings"].model.value)
                advertised = catalog(opts["settings"], policy, profiles.support, scale=opts["scale"],
                                     audio=False, thresholds=(), caps=engine.capabilities,
                                     defaults=Sampling(reset_on_frame=False))
                checked = decode(encode(advertised))
                self.assertEqual(checked.defaults.hz, 60.)
                self.assertNotIn("hz", checked.editable)
                self.assertNotIn(b"max_hz", encode(checked))
                self.assertNotIn(b"suggested_hz", encode(checked))
                with self.assertRaises(PermissionError):
                    checked.check(replace(checked.defaults, hz=1.))
                self.assertAlmostEqual(opts["settings"].cadence.delay(0, 0, False), 1 / 60)

    def test_desktop_profile_defaults_and_explicit_override(self):
        sample = Path(__file__).parents[2] / "deployment/examples/desktop-server.toml"
        for name in ("QWEN", "DEEPSEEK"):
            config = tomllib.loads(sample.read_text(encoding="utf8"))
            config["server"]["model"] = name
            for role in ("foreground", "background"):
                config[role].update(version="synthetic", lease="test")
            opts = server_options(config)
            self.assertEqual(opts["settings"].cadence, Cadence(2.))
            self.assertEqual(opts["settings"].memory.threshold, 384 * 1024)
            self.assertNotEqual(opts["background"].path, opts["foreground"].path)
            config["background"] = config["foreground"].copy()
            same = server_options(config)
            self.assertEqual(same["foreground"], same["background"])
            if name == "QWEN":
                config["foreground"].update(ranks=2, runtime_digest="sample")
                config["background"] = dict(config["foreground"], rank=1)
                dp = server_options(config)
                self.assertEqual(dp["background"], replace(dp["foreground"], rank=1))
                self.assertEqual(dp["foreground"].request()["expected_ranks"], 2)
                self.assertEqual(dp["background"].request()["expected_profile"], "sample")
                config["background"]["rank"] = 2
                with self.assertRaises(ValueError):
                    server_options(config)
            del config["background"]
            if "memory" in config:
                with self.assertRaisesRegex(ValueError, "background"):
                    server_options(config)
                del config["memory"]
            config["observation"].update(hz=3.5, early=False)
            config["server"].update(early_voice=False, show_progress=False, continuous_task=True)
            flags = server_options(config)["settings"]
            self.assertFalse(flags.actions.show_progress or flags.early_voice)
            self.assertTrue(flags.continuous_task)
            standalone = server_options(config)
            self.assertEqual(standalone["settings"].cadence, Cadence(3.5, early=False))
            self.assertIsNone(standalone["settings"].memory)
            self.assertIsNone(standalone["background"])

    async def test_live_contracts_match_both_memory_policies(self):
        self.assertEqual(get_type_hints(Runtime.serve), get_type_hints(LiveRuntime.serve))
        engine = MockEngine(Model.QWEN.value)
        for background in (None, engine):
            h = assemble(engine=engine, bg=background).harness
            self.assertIsInstance(h, Harness)
            self.assertIsInstance(h.actions, Dispatcher)
            self.assertIsInstance(h.memory, Memory)
            self.assertEqual(isinstance(h.memory, PrefillMemory), background is None)
            self.assertIsNone(await h.memory.stage())
            self.assertEqual(h.memory.handoff_timeout,
                             None if background is None else SETTINGS.memory.handoff_timeout)

    async def test_only_harness_advances_the_video_gap(self):
        h = assemble().harness
        h.video_status("failed", through_seq=19)
        h.video_status("eof", through_seq=12)
        self.assertFalse(h.video_live)
        self.assertEqual(h.inbox.video_floor, 19)
        h.video_status(None)
        self.assertTrue(h.video_live)
        self.assertEqual(h.video_floor, 19)

    async def test_compatible_only_when_explicit_and_never_eager(self):
        engine = MockEngine(Model.QWEN.value)
        single = assemble(engine=engine)
        self.assertIsInstance(single.harness.memory, History)
        self.assertEqual(single.compaction, "no_background")
        off = assemble(replace(SETTINGS, memory=None), engine=engine, bg=engine)
        self.assertEqual(off.compaction, "disabled")
        same = assemble(engine=engine, bg=engine)
        self.assertEqual(same.compaction, "enabled")
        self.assertIsInstance(same.harness.memory, ContinuousHistory)
        other = MockEngine(Model.QWEN.value)
        explicit = assemble(engine=engine, bg=other)
        self.assertIs(explicit.harness.memory.background, other)
        self.assertEqual(engine.sessions + other.sessions, [])
        for kwargs in (dict(engine=MockEngine(Model.DEEPSEEK.value)),
                       dict(bg=MockEngine(Model.DEEPSEEK.value))):
            with self.assertRaises(ValueError):
                assemble(**kwargs)
        with self.assertRaisesRegex(ValueError, "reset"):
            assemble(replace(SETTINGS, sampling=SessionOptions(reset_on_frame=True)))

    async def test_request_intersection_and_one_grant(self):
        for model in Model:
            live = assemble(replace(SETTINGS, model=model))
            self.assertEqual(live.harness.actions.options, SETTINGS.actions)
            self.assertTrue(live.runtime.voice.early)
            self.assertEqual(live.runtime.voice.paired_early, model is Model.QWEN)
            self.assertFalse(hasattr(live.runtime, "frame_speech"))
            self.assertEqual(live.runtime.cadence.hz, 1.5)
            self.assertEqual(live.harness.language, "en")
            self.assertIn("Reply in English", live.harness.memory.instruction)
            chinese = assemble(replace(SETTINGS, model=model, language="zh"))
            self.assertEqual(chinese.harness.language, "zh")
            self.assertIn("Reply in Simplified Chinese", chinese.harness.memory.instruction)
            await live.observer.ingest(Video(frame(10), b"synthetic"))
            view = live.observer.select(after_seq=None)
            self.assertIs(view.display, DISPLAY)
            self.assertEqual(live.observer.to_source(view, 10, 20), DISPLAY.point(10, 20))
        missing = Endpoint(DISPLAY, ActionOptions(stream_type=False), False)
        opts = replace(SETTINGS, language="en", manual_priority=False)
        live = assemble(opts, missing)
        self.assertIn("Stay on standby", live.harness.task)
        self.assertIn("Reply in English", live.harness.memory.instruction)
        self.assertFalse(live.harness.actions.manual_priority)
        self.assertFalse(hasattr(live.runtime, "frame_speech"))
        self.assertIsNone(live.runtime.voice)
        actions = live.harness.actions.options
        self.assertFalse(actions.type_paste or actions.stream_type or actions.mouse_holds
                         or actions.key_holds or actions.persistent_marks)
        limited = assemble(grant=replace(GRANT, audio=False, input=False, overlay=False))
        self.assertIsNone(limited.runtime.voice)
        self.assertNotIn("exec_command", str(limited.harness.tools))
        self.assertNotIn("annotate", str(limited.harness.tools))

    async def test_user_disables_individual_features(self):
        opts = replace(SETTINGS.actions, stream_type=False, type_paste=False,
                       show_progress=False, stream_say=False)
        live = assemble(replace(SETTINGS, actions=opts, early_voice=False))
        self.assertEqual(live.harness.actions.options, opts)
        self.assertFalse(live.runtime.voice.early)
        self.assertIn("js", str(live.harness.tools))
        self.assertIn("say", str(live.harness.tools))
