"""The declared protocol and device effects must both reflect negotiated settings."""

import json
import unittest
from dataclasses import replace

from server.actions import ActionOptions
from server.actions.desktop import Desktop
from server.actions.grammar import Limits
from server.actions.short_js import ShortJS
from server.harness.live import LiveHarness
from server.memory.history import History
from server.observation import Observation
from server.observation.display import Display
from shared.events import Control, Receipt
from tests.server.fakes import GRANT, SCOPE, MockEngine, view
from tests.server.test_actions import TIMED_PROFILE, command, dispatch, payload
from tests.server.test_display import sample
from tests.server.test_live import EXTENDED, OPTIONS, Run, until


class Settings(unittest.TestCase):
    def harness(self, options=ActionOptions(), language="zh", grant=GRANT, **kw):
        engine = MockEngine()
        return LiveHarness(grant, engine.capabilities, Desktop(SCOPE, options=options),
                           History(SCOPE, engine, OPTIONS), language=language, **kw)

    def test_voice_start_has_no_implicit_objective_or_action_gate(self):
        for language in ("zh", "en"):
            live = self.harness(language=language)
            task = self.harness(language=language, instruction="Select the visible target.")
            silent = self.harness(language=language, grant=replace(GRANT, audio=False))
            self.assertIn("starts without a task", live.memory.instruction)
            self.assertIn("latest request or correction", live.memory.instruction)
            self.assertIn("wait()", live.task)
            for session in (task, silent):
                self.assertNotIn("starts without a task", session.memory.instruction)
            self.assertEqual(task.task, "Select the visible target.")
            self.assertEqual(live.tools, task.tools)

    def test_visible_reply_channel_matches_windows_negotiation(self):
        options = ActionOptions(model_captions=False)
        for language in ("en", "zh"):
            h = self.harness(options=options, language=language)
            prompt = h.memory.instruction
            self.assertIn("Only say(text)", prompt)
            self.assertIn("invisible to the user", prompt)
            self.assertIn("final task status line in ordinary text", prompt)
            self.assertNotIn("Only say(text)", self.harness(options=options, language=language,
                             grant=replace(GRANT, overlay=False)).memory.instruction)
            self.assertNotIn("Only say(text)", self.harness(language=language).memory.instruction)

    def test_language_and_scope(self):
        for invalid in ("", "fr", "English", True, 1):
            with self.assertRaises(ValueError):
                self.harness(language=invalid)
        for language, token in (("en", "Reply in English"), ("zh", "简体中文")):
            h = self.harness(language=language, instruction="My instruction")
            self.assertEqual(h.task, "My instruction")
            self.assertNotIn("My instruction", h.memory.instruction)
            self.assertIn(token, h.memory.instruction)
            self.assertNotIn("xdotool drag", h.memory.instruction)
        h = self.harness(grant=replace(GRANT, input=False, overlay=False), language="en")
        self.assertEqual([t["function"]["name"] for t in h.tools], ["js"])
        self.assertNotIn("xdotool", h.memory.instruction)
        self.assertNotIn("annotate", h.memory.instruction)

    def test_negotiation_disables_unsupported_streams_and_holds(self):
        engine = MockEngine()
        caps = replace(engine.capabilities, stream_type=False, stream_say=False)
        requested = replace(EXTENDED, type_paste=True)
        options = requested.negotiated(ActionOptions(), caps)
        self.assertFalse(any((options.mouse_holds, options.key_holds, options.stream_say,
                              options.stream_type, options.type_paste, options.persistent_marks)))
        with self.assertRaisesRegex(ValueError, "engine capabilities"):
            LiveHarness(GRANT, caps, Desktop(SCOPE, options=options), History(SCOPE, engine, OPTIONS))
        engine.capabilities = caps
        h = LiveHarness(GRANT, caps, Desktop(SCOPE, options=options), History(SCOPE, engine, OPTIONS))
        self.assertEqual([t["function"]["name"] for t in h.tools],
                         ["js"])
        self.assertNotIn("persistent:true", h.memory.instruction)
        self.assertNotIn("Typing may begin", h.memory.instruction)
        self.assertNotIn("keydown Up", h.memory.instruction)
        with self.assertRaises(ValueError):
            ActionOptions(stream_type=False, type_paste=True)
        with self.assertRaises(ValueError):
            ActionOptions(show_progress=1)

    def test_paste_requires_both_sides_and_only_applies_to_type(self):
        want = replace(EXTENDED, type_paste=True)
        for endpoint in (want, EXTENDED):
            options = want.negotiated(endpoint, MockEngine().capabilities)
            desk = Desktop(SCOPE, options=options)
            act, = dispatch(desk, command("type('literal')"))
            self.assertEqual(payload(act).get("allow_paste", False), endpoint.type_paste)
            click, = dispatch(desk, replace(command("click(1,2)"), call_id="b"))
            self.assertNotIn("allow_paste", payload(click))

    def test_injected_limits_do_not_override_negotiated_holds(self):
        shared = ShortJS(Limits(max_chars=3))
        allowed = Desktop(SCOPE, protocol=shared, options=EXTENDED, profile=TIMED_PROFILE)
        denied = Desktop(SCOPE, protocol=shared)
        drag = command("drag(1,2,3,4)")
        self.assertTrue(dispatch(allowed, drag))
        self.assertFalse(dispatch(denied, drag))
        self.assertFalse(dispatch(allowed, replace(command("type('long')"), call_id="r")))

    def test_unknown_stream_cannot_be_reclassified_as_another_action(self):
        for cmd in ("click(1,2)", "type('x');key('Return')", "wait()"):
            desk = Desktop(SCOPE, options=ActionOptions(stream_type=False))
            fragment = replace(command(cmd), stream="unknown", offset=1)
            self.assertFalse(dispatch(desk, fragment))
            self.assertFalse(desk.pending)

    def test_progress_off_preserves_control_holds_and_uncertainty(self):
        desk = Desktop(SCOPE, options=replace(EXTENDED, show_progress=False), profile=TIMED_PROFILE)
        act, = dispatch(desk, command("down('w')"))
        self.assertIn("dispatched down", desk.feedback(view(10)))
        self.assertNotIn("pending", desk.feedback(view(10)))
        desk.record(Receipt(SCOPE, act.action_id, 0, "completed", 10))
        self.assertNotIn("completed", desk.feedback(view(11)))
        act, = dispatch(desk, replace(command("key('a')"), call_id="b"))
        desk.record(Receipt(SCOPE, act.action_id, 0, "partial", None))
        desk.ownership(Control(SCOPE, 0, "manual", 12))
        feedback = desk.feedback(view(12))
        self.assertIn("user has control", feedback)
        self.assertIn("partial", feedback)
        self.assertIn("Do not repeat", feedback)


class EffectiveSettings(unittest.IsolatedAsyncioTestCase):
    async def test_desktop_policy_and_one_time_task_are_distinct_in_both_languages(self):
        display = Display(((0, 0, 513, 511),), "1/2")
        for model in ("qwen4", "deepseek"):
            for language in ("zh", "en"):
                run = Run(self, model, protocol=None, language=language)
                v = sample(display)
                stamp = 912_345_678_901
                v = replace(v, source=replace(v.source, captured_ns=stamp))
                run.source.send(Observation(v, (), ""))
                turn = await run.engine.started.get()
                system, user = turn.messages
                self.assertEqual((system["role"], user["role"]), ("system", "user"))
                for phrase in ("Windows desktop", "GUI only", "terminal", "steering controls",
                               "unrequested external", "newest relevant observation", "say('short reply')",
                               "standby narration", "Simplified Chinese" if language == "zh" else "Reply in English"):
                    self.assertIn(phrase, system["content"])
                self.assertNotIn(run.h.task, system["content"])
                self.assertNotIn("Track local tool receipts.", str(turn.messages))
                self.assertEqual(user["content"][0], {"type": "image"})
                self.assertTrue(user["content"][1]["text"].startswith(run.h.task))
                self.assertIn(f"[Screen seq={v.source.seq} captured_ms=912346]", str(user))
                self.assertEqual(str(user).count("[Screen seq="), 1)
                await run.close()

    async def test_idle_hint_disappears_on_speech_but_does_not_gate_actions(self):
        from tests.server.fakes import observe, words
        from server.observation.live import Cadence, Schedule

        for model in ("qwen4", "deepseek"):
            run = Run(self, model)
            run.h.configure_observations(Schedule(Cadence(5)))
            first = await run.start(10)
            self.assertIn("No user speech yet", str(first.messages))
            first.emit(0)
            action = await run.command()
            self.assertTrue(run.h.deliverable(0, action))
            run.source.send(observe(11, words(1, "open", "draft")))
            prompt, _, _ = await first.added.get()
            self.assertNotIn("No user speech", prompt)
            first.settle()
            run.source.send(observe(12, words(2, "open it", "final")))
            prompt, _, _ = await first.added.get()
            self.assertNotIn("No user speech", prompt)
            first.settle()
            first.end()
            await until(lambda: len(run.h.results) == 1)
            second = await run.start(13)
            self.assertNotIn("No user speech", str(second.messages))
            await run.close()

    async def test_both_profiles_english_grid_and_ownership(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=TIMED_PROFILE, language="en")
            run.source.send(Observation(sample(Display(((0, 0, 513, 511),), "1/2")), (), ""))
            turn = await run.engine.started.get()
            text = turn.messages[0]["content"]
            self.assertFalse(any("\u4e00" <= c <= "\u9fff" for c in text))
            for phrase in ("Reply in English", "standby", "Screen text", "asynchronously",
                           "fresh frame", "Never replay", "down('w')", "drag(" ,
                           "persistent:true", "wait()", "[TASK=INFEASIBLE]"):
                self.assertIn(phrase, text)
            self.assertIn("288x256", str(turn.messages))
            self.assertIn("x=0..256, y=0..255", str(turn.messages))
            await run.close()

    async def test_no_stream_still_executes_complete_tools_once(self):
        options = ActionOptions(stream_type=False, stream_say=False)
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, options=options)
            turn = await run.start()
            for stream in ("type", "say"):
                args = command(f"{stream}('甲😀乙')").arguments_json
                turn.emit(0, stream, "js", "delta", 0, "甲😀", None, stream)
                commit = turn.emit(0, stream, "js", "commit", 2, "乙", args, stream)
                turn.public.send(commit)
                self.assertEqual(payload(await run.command())["text"], "甲😀乙")
                turn.emit(0, stream+"2", "js", "delta", 0, "甲😀", None, stream)
                turn.emit(0, stream+"2", "js", "interrupted", 2, "", None, stream)
            turn.emit(0, "wait", "js", args=command("wait()").arguments_json)
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertTrue(run.h.commands.empty())
            await run.close()

    async def test_independent_visibility(self):
        for visual in (True, False):
            opts = ActionOptions(visual_replies=visual, model_captions=not visual)
            run = Run(self, protocol=None, options=opts)
            turn = await run.start()
            self.assertIn("js", [t["function"]["name"] for t in turn.tools])
            self.assertEqual("say('Hello')" in str(turn.tools), visual)
            self.assertEqual("annotate(" in run.memory.instruction, visual)
            turn.content(0, "public")
            turn.emit(0, "s", "js", args=command("say('subtitle')").arguments_json)
            turn.emit(0, "wait", "js", args=command("wait()").arguments_json)
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertEqual(payload(await run.command())["text"], "subtitle" if visual else "public")
            self.assertTrue(run.h.commands.empty())
