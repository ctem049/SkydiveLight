"""Exercise the same settings and per-grant policy as the native clients."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from client.app.macos.choices import restore_preferences
from client.app.preferences import ProfileSettings, speech_choices
from deployment.profiles import Profiles
from deployment.server import speech_policy
from inference.api import Sampling
from inference.models import Model
from server.speech.asr import SpeechSettings
from server.speech.nemotron import StreamingSentence, sentence_factory
from shared.protocol.failures import HandshakeRejected, Rejection
from shared.wire import decode, encode
from tests.integration.test_deployment import SETTINGS
from tests.integration.test_preferences import OFFER
from tests.server.fakes import MockEngine
from transport import signaling as sig


class SpeechLanguage(IsolatedAsyncioTestCase):
    async def profile(self, model=Model.QWEN, dual=True):
        engine = MockEngine(model.name.lower())
        engine.defaults = Sampling(reset_on_frame=False)

        @asynccontextmanager
        async def connector(target):
            yield engine

        policy = dict(editable=["language", "asr_language"], asr_socket="zh.sock", allow_input=True)
        if dual:
            policy["asr_en_socket"] = "en.sock"
        options = dict(settings=replace(SETTINGS, model=model, language="zh"), foreground=1,
                       background=None, scale="fixed")
        profiles = Profiles(options, policy, {b"test"}, connector=connector)
        with patch.object(Path, "is_socket", return_value=True):
            await profiles.probe(b"test")
        return profiles

    async def test_per_grant_and_per_model(self):
        for model in Model:
            profiles = await self.profile(model)
            self.assertEqual(profiles.speech_endpoint(replace(OFFER, preferences=None)), ("zh.sock", None))
            for ui in ("zh", "en"):
                for override in (None, "zh", "en"):
                    prefs = replace(profiles.catalog.defaults, language=ui, asr_language=override)
                    offer = replace(OFFER, preferences=prefs)
                    self.assertEqual(decode(encode(offer)), offer)
                    self.assertEqual(b"asr_language" in encode(offer), override is not None)
                    self.assertEqual(profiles.resolve(offer)["settings"].language, ui)
                    self.assertEqual(profiles.speech_endpoint(offer), ((override or ui) + ".sock", None))
                    self.assertEqual(profiles.catalog.check(prefs), prefs)
            self.assertIsNone(profiles.catalog.defaults.asr_language)

    async def test_configuration_and_old_servers(self):
        with self.assertRaises(ValueError):
            speech_policy(dict(server=dict(asr_en_socket="en.sock")))
        profiles = await self.profile(dual=False)
        self.assertNotIn("asr_language", profiles.catalog.editable)
        prefs = replace(profiles.catalog.defaults, language="en")
        self.assertEqual(profiles.speech_endpoint(replace(OFFER, preferences=prefs)), ("zh.sock", None))
        with self.assertRaises(PermissionError):
            profiles.resolve(replace(OFFER, preferences=replace(prefs, asr_language="zh")))
        for bad in ("", "xx", "tcp://host", False):
            with self.assertRaises(ValueError):
                replace(prefs, asr_language=bad)

    async def test_endpoint_failure_does_not_redirect_or_require_audio(self):
        profiles = await self.profile()
        prefs = replace(profiles.catalog.defaults, asr_language="en")
        offer = replace(OFFER, preferences=prefs, grant=replace(OFFER.grant, audio=True))
        with patch.object(Path, "is_socket", lambda path: path.name == "zh.sock"):
            with self.assertRaises(HandshakeRejected) as denied:
                profiles.validate(offer)
            self.assertEqual(denied.exception.reason, Rejection.AUDIO)
            profiles.validate(replace(offer, grant=replace(offer.grant, audio=False), voice_receipts=False))

    async def test_clients_restore_override_and_clear(self):
        catalog = (await self.profile()).catalog
        with TemporaryDirectory() as root:
            settings = ProfileSettings(None, root, "zh")
            settings.load(catalog)
            settings.save(asr_language="en")
            saved = ProfileSettings(None, root, "zh")
            saved.load(catalog)
            self.assertEqual((saved.selected.language, saved.selected.asr_language), ("zh", "en"))
            saved.save(asr_language=None)
            settings.load(catalog)
            self.assertIsNone(settings.selected.asr_language)
        prefs = restore_preferences(catalog, {"settings": {"language": "en", "asr_language": "zh"}})
        self.assertEqual((prefs.language, prefs.asr_language), ("en", "zh"))
        self.assertEqual(list(speech_choices(lambda zh, en: zh).values()), [None, "zh", "en"])

    async def test_rollover_requires_identical_audio_and_two_text_matches(self):
        first, tail, new = (bytes([v, 64]) * 320 for v in (1, 2, 3))
        cfg = SpeechSettings(window=3, overlap=1)
        for same_audio, heard, expected in (
            (True, "And click the", "blue button"),
            (False, "And click the", "And click the blue button"),
            (True, "click again", "And click the blue button"),
            (True, "", "And click the blue button"),
        ):
            create = sentence_factory()
            events = []

            def decode_window(chunks, preview):
                pcm = b"".join(chunks)
                if pcm == tail:
                    if not heard:
                        raise RuntimeError("no replay evidence")
                    return heard
                if pcm == first * 2 + tail:
                    return "Open and click the"
                preview("And")
                preview("And click the")
                preview("And click the blue")
                return "And click the blue button"

            for uid, frames in (("a", [first, first, tail]), ("b", [tail if same_audio else first, new])):
                sentence = create(uid, decode_window, events.append, cfg, 1)
                for i, block in enumerate(frames, 1):
                    sentence.add(i, block)
                sentence.end()
                await asyncio.wait_for(sentence.task, 2)
                await sentence.close()
            self.assertEqual(events[-1]["text"], expected)
            if expected == "blue button":
                self.assertEqual([e["text"] for e in events if e["kind"] == "partial"], ["blue"])

    async def test_stream_once_including_silence_and_no_late_commit(self):
        for cancel in (True, False):
            heard, events = [], []
            started = asyncio.Event()
            loop = asyncio.get_running_loop()

            def decode_stream(blocks, preview):
                for block in blocks:
                    heard.append(block)
                    preview("open")
                    loop.call_soon_threadsafe(started.set)
                return "open window"

            s = StreamingSentence("test", decode_stream, events.append, SpeechSettings(), 1)
            s.add(1, bytes(640))
            s.add(2, b"\xff\x40" * 320)
            for i in range(3, 10):
                s.add(i, bytes(640))
            await asyncio.wait_for(started.wait(), 2)
            self.assertIn("partial", [e["kind"] for e in events])
            if not cancel:
                s.end()
                await asyncio.wait_for(s.task, 2)
                self.assertEqual(b"".join(heard), bytes(s.pcm))
            await asyncio.wait_for(s.close(), 2)
            self.assertEqual([e["text"] for e in events if e["kind"] == "final"],
                             [] if cancel else ["open window"])
