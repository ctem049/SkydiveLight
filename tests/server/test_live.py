import asyncio
import json
from dataclasses import replace
import unittest

from inference.api import Engine, Generation, InferenceSession, SessionOptions
from server.actions import ActionOptions
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.memory.history import History
from shared.events import Action, Control, Overlay, Receipt
from shared.protocol.desktop import WINDOWS

from tests.server.fakes import GRANT, SCOPE, MockEngine, Pipe, mock_bridge, observe, words


EXTENDED = ActionOptions(timed_keys=True, input_ownership=True, key_holds=True, mouse_holds=True,
                         persistent_marks=True)
OPTIONS = SessionOptions(max_tokens=1024, thinking=64, reset_on_frame=False)


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0)


class Run:
    def __init__(self, case, model="qwen4", grant=GRANT, policy=None, protocol=Structured(),
                 *, options=EXTENDED, language="zh", instruction=None, profile=WINDOWS, clear_queue=False,
                 continuous_task=False):
        self.engine = MockEngine(model)
        self.memory = History(grant.scope, self.engine, OPTIONS, policy)
        self.actions = Desktop(grant.scope, protocol=protocol, options=options, profile=profile,
                               clear_queue=clear_queue)
        self.h = LiveHarness(grant, self.engine.capabilities, self.actions, self.memory,
                             bridge_factory=mock_bridge, language=language, instruction=instruction,
                             continuous_task=continuous_task)
        self.source = Pipe()
        self.session = self.engine.session(options=OPTIONS)
        self.public = []
        self.task = asyncio.create_task(self.consume())
        case.addAsyncCleanup(self.close)

    async def consume(self):
        async for event in self.h.run(self.session, self.source()):
            self.public.append(event)

    async def close(self):
        if not self.task.done():
            await self.h.control(Control(self.h.grant.scope, self.h.generation + 1, "revoke"))
        await asyncio.wait_for(self.task, 2)

    async def start(self, seq=10, *transcripts):
        self.source.send(observe(seq, *transcripts))
        return await self.engine.started.get()

    async def command(self):
        return (await asyncio.wait_for(self.h.commands.get(), 2))[1]


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_alone_proves_initial_prefix_and_one_continuation(self):
        from inference.api import Progress
        for model in ("qwen4", "deepseek"):
            run = Run(self, model)
            observed = []
            run.h.on_observed = observed.append
            turn = await run.start(10)
            run.source.send(observe(11))
            await turn.added.get()
            # Resolve through the terminal packet before the early waiter can run.
            turn.progress[0] = Progress("committed_no_output", boundary_ns=100)
            turn.progress[1] = Progress("applied", applied_ns=102)
            turn.end()
            await until(lambda: bool(run.h.dispositions))
            self.assertEqual(observed, [10, 11])
            self.assertEqual([x[2] for x in run.h.dispositions], ["committed_no_output", "applied"])
            self.assertIsNone(turn.result.revisions[0].progress.applied_ns)

    async def test_revision_applied_before_first_output_reports_initial_once_in_order(self):
        run = Run(self)
        seen = []
        run.h.on_observed = seen.append
        turn = await run.start(115)
        run.source.send(observe(117))
        await turn.added.get()
        turn.settle()
        await until(lambda: len(seen) == 2)
        turn.emit(1)
        await run.command()
        self.assertEqual(seen, [115, 117])

    async def test_both_profiles_old_click_slow_execution_new_audio_text_and_final(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run = Run(self, model)
                turn = await run.start(10, words(0, "点开", "draft"))
                self.assertIsInstance(run.engine, Engine)
                self.assertIsInstance(turn, Generation)
                self.assertIsInstance(run.session, InferenceSession)
                self.assertEqual(run.session.sampling.max_tokens, OPTIONS.max_tokens)
                self.assertEqual(run.session.sampling.thinking, OPTIONS.thinking)
                self.assertFalse(run.session.sampling.reset_on_frame)
                self.assertEqual([t["function"]["name"] for t in turn.tools],
                                 ["click", "type", "say", "wait_for_observation", "update_plan"])
                run.source.send(observe(11, words(1, "停止，改点左边", "correction")))
                text, image, update = await turn.added.get()
                self.assertIn("改点左边", text)
                self.assertEqual((image.seq, update.revision), (11, 1))
                turn.settle()
                turn.emit(0)
                click = await run.command()
                self.assertIsInstance(click, Action)
                self.assertEqual(json.loads(click.arguments_json), {"x": 20, "y": 60})
                self.assertEqual(click.basis.frame.capture_id, "capture-10")
                self.assertEqual((click.basis.request_id, click.basis.revision), (turn.id, 0))
                run.source.send(observe(None, words(2, "取消这个说法", "correction")))
                text, image, update = await turn.added.get()
                self.assertIn("click pending", text)
                self.assertIsNone(image)
                self.assertEqual(update.frame_seq, 11)
                turn.settle()
                turn.emit(2, "b", "say", args='{"text":"好"}')
                say = await run.command()
                self.assertIsInstance(say, Overlay)
                self.assertEqual((say.basis.frame.seq, say.basis.revision), (11, 2))
                self.assertEqual(run.h.generation, 0)
                run.actions.record(Receipt(SCOPE, click.action_id, 0, "completed", 5))
                run.source.send(observe(12))
                text, image, _ = await turn.added.get()
                self.assertIn("completed (0.0 ms before capture)", text)
                self.assertEqual(image.seq, 12)
                turn.settle()
                turn.end()
                await until(lambda: len(run.h.results) == 1)
                self.assertFalse(run.task.done())
                self.assertTrue(run.h.commands.empty())
                second = await run.start(None, words(3, "迟到终稿"))
                self.assertIs(turn.session, second.session)
                self.assertEqual(second.mode, "resume")
                self.assertIn("迟到终稿", second.messages[0])
                self.assertEqual(second.seq, 12)
                second.emit(0)
                self.assertEqual((await run.command()).basis.frame.seq, 12)
                second.end()
                await run.close()

    async def test_dispositions_and_end_race(self):
        for status in ("not_applied", "committed_no_output", "unconfirmed", "cancelled"):
            with self.subTest(status=status):
                run = Run(self)
                turn = await run.start()
                run.source.send(observe(11, words(1, "late")))
                await turn.added.get()
                turn.end(disposition=status)
                await until(lambda: len(run.h.results) == 1)
                self.assertEqual(run.h.dispositions[-1][2], status)
                if status == "not_applied":
                    second = await run.engine.started.get()
                    self.assertIn("late", second.messages[0])
                    self.assertEqual(second.seq, 11)
                else:
                    second = await run.start(12)
                    self.assertNotIn("late", second.messages[0])
                second.end()
                await run.close()

    async def test_busy_keeps_latest_frame_and_final_replaces_draft(self):
        run = Run(self)
        turn = await run.start()
        turn.reject_once = True
        run.source.send(observe(11, words(0, "old", "draft")))
        await until(lambda: not turn.reject_once)
        run.source.send(observe(12, words(1, "final")), observe(11, words(0, "old")))
        text, image, _ = await turn.added.get()
        self.assertEqual(image.seq, 12)
        self.assertIn("final", text)
        self.assertNotIn("old", text)
        turn.end()

    async def test_cancel_drops_unread_and_never_replays(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0)
        await run.command()
        run.source.send(observe(11, words(1, "do not replay")))
        await turn.added.get()
        turn.emit(0, "unread")
        await run.h.control(Control(SCOPE, 1, "cancel"))
        await until(lambda: len(run.h.results) == 1)
        self.assertTrue(turn.cancelled)
        self.assertEqual(run.h.results[-1].reason, "cancelled")
        self.assertTrue(run.h.commands.empty())
        second = await run.start(12)
        self.assertNotIn("do not replay", str(second.messages))
        second.emit(0)
        self.assertEqual((await run.command()).generation, 1)
        second.end()

    async def test_mismatched_basis_and_unapplied_have_no_authority(self):
        run = Run(self)
        turn = await run.start()
        run.source.send(observe(11))
        await turn.added.get()
        f = turn.emit(1)
        turn.public.send(replace(f, request_id="alien"), replace(f, frame_seq=12),
                         replace(f, revision=9))
        turn.content(0, "visible")
        self.assertIsInstance(await run.command(), Overlay)
        self.assertEqual(len(run.public), 1)
        turn.end(disposition="unconfirmed")

    async def test_stream_unicode_commit_overlap_and_interruption(self):
        run = Run(self)
        turn = await run.start()
        for name in ("type", "say"):
            for offset, text in [(0, "甲😀"), (0, "甲😀"), (1, "😀乙")]:
                turn.emit(0, name, name, "delta", offset, text, None, name)
            commit = turn.emit(0, name, name, "commit", 3, "尾", '{"text":"甲😀乙尾"}', name)
            turn.public.send(commit)
            parts = [await run.command() for _ in range(3)]
            field = "arguments_json" if name == "type" else "payload_json"
            self.assertEqual([json.loads(getattr(p, field))["text"] for p in parts],
                             ["甲😀", "乙", "尾"])
            turn.emit(0, name+"2", name, "delta", 0, "前", None, name)
            turn.emit(0, name+"2", name, "interrupted", 1, "", None, name)
            turn.emit(0, name+"2", name, "commit", 1, "后", '{"text":"前后"}', name)
            prefix = json.loads(getattr(await run.command(), field))
            self.assertEqual(prefix["text"], "前")
            if name == "type":
                self.assertEqual((await run.command()).phase, "cut")
            if name == "say":
                cancel = json.loads((await run.command()).payload_json)
                self.assertEqual(cancel["uid"], prefix["uid"])
                self.assertEqual(cancel["phase"], "cancel")
                self.assertEqual(cancel["text"], "")
        run.source.send(observe(11))
        feedback, _, _ = await turn.added.get()
        self.assertIn("type interrupted", feedback)
        self.assertIn("say interrupted", feedback)
        self.assertNotIn("前", feedback)
        turn.settle()
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertTrue(run.h.commands.empty())

    async def test_repeated_wait_before_eos_keeps_incremental_images_and_ordered_tickets(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run = Run(self, model)
                previous = None
                for seq in range(10, 26):
                    turn = await run.start(seq)
                    self.assertEqual(turn.mode, "resume" if previous else "turn")
                    self.assertEqual([img.seq for img in turn.images], [seq])
                    if previous:
                        self.assertEqual([r["tool_call_id"] for r in turn.session.received], [previous])
                    tool = turn.emit(0, "w", "wait_for_observation", args="{}")
                    await until(lambda: tool in run.public or turn.cancelled)
                    self.assertFalse(turn.cancelled)
                    self.assertTrue(run.h.commands.empty())
                    turn.end()
                    await until(lambda: bool(run.h.results) and run.h.results[-1].request_id == turn.id)
                    self.assertEqual(run.h.results[-1].reason, "stop")
                    previous = tool.call_id
                await run.close()

    async def test_wait_keeps_pending_actions_and_audio_across_natural_end(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0)
        click = await run.command()
        wait = turn.emit(0, "w", "wait_for_observation", args="{}")
        await until(lambda: wait in run.public)
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertFalse(turn.cancelled)
        self.assertTrue(run.h.commands.empty())
        self.assertTrue(run.engine.started.queue.empty())
        self.assertIn(click.action_id, run.actions.pending)
        self.assertEqual(run.h.generation, 0)
        second = await run.start(None, words(2, "new"))
        self.assertIs(second.session, run.session)
        self.assertIn("click pending", str(second.messages))
        self.assertEqual(second.mode, "resume")
        self.assertEqual(second.images, [])
        self.assertEqual(second.seq, 10)
        second.emit(0, "w", "wait_for_observation", args="{}")
        second.end()
        await until(lambda: len(run.h.results) == 2)
        third = await run.start(11)
        self.assertEqual(third.seq, 11)
        self.assertTrue(run.h.commands.empty())

    async def test_real_cancel_during_wait_cannot_reuse_or_replay_the_cancelled_turn(self):
        run = Run(self)
        turn = await run.start()
        wait = turn.emit(0, "w", "wait_for_observation", args="{}")
        await until(lambda: wait in run.public)
        await run.h.control(Control(SCOPE, 1, "cancel"))
        await until(lambda: bool(run.h.results))
        self.assertTrue(turn.cancelled)
        self.assertIsNone(run.h.history)
        second = await run.start(11)
        self.assertEqual(second.mode, "turn")
        self.assertEqual([img.seq for img in second.images], [10, 11])
        self.assertTrue(run.h.commands.empty())

    async def test_wait_still_accepts_new_video_and_speech_before_eos(self):
        run = Run(self)
        turn = await run.start()
        wait = turn.emit(0, "w", "wait_for_observation", args="{}")
        await until(lambda: wait in run.public)
        run.source.send(observe(11, words(1, "new speech")))
        text, image, update = await turn.added.get()
        self.assertIn("new speech", text)
        self.assertEqual(image.seq, 11)
        turn.settle()
        turn.emit(update.revision, "move", "click", args='{"x":1,"y":1}')
        self.assertEqual((await run.command()).basis.frame.seq, 11)
        turn.end()
        await until(lambda: bool(run.h.results))
        second = await run.start(12)
        self.assertEqual(second.mode, "resume")
        self.assertEqual([img.seq for img in second.images], [12])
        self.assertEqual([r["tool_call_id"] for r in run.session.received],
                         [wait.call_id, f"{turn.id}/move"])

    async def test_wait_with_natural_eos_drains_terminal_before_resume(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model)
            turn = await run.start()
            turn.emit(0, "wait", "wait_for_observation", args="{}")
            turn.emit(0, "after")
            turn.end()
            self.assertTrue(turn.closed)
            self.assertIsNone(turn.result)
            await until(lambda: bool(run.h.results))
            self.assertEqual(len(run.h.results), 1)
            self.assertEqual(run.h.results[0].reason, "stop")
            self.assertIs(run.h.history, turn.result.history)
            self.assertFalse(turn.cancelled)
            self.assertEqual((await run.command()).name, "click")
            self.assertTrue(run.h.commands.empty())
            second = await run.start(11)
            self.assertEqual(second.mode, "resume")
            self.assertEqual([r["tool_call_id"] for r in run.session.received],
                             [f"{turn.id}/wait", f"{turn.id}/after"])
            await run.close()

    async def test_wait_preserves_inflight_revision_and_rejects_parameters(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0, "bad", "wait_for_observation", args='{"seconds":1}')
        turn.emit(0, "bad2", "wait_for_observation", phase="delta", args="{}")
        turn.emit(0, "old1", "sleep", args="{}")
        turn.emit(0, "old2", "view_image", args="{}")
        run.source.send(observe(11))
        await turn.added.get()
        turn.emit(0, "wait", "wait_for_observation", args="{}")
        turn.emit(0, "before_new_frame")
        self.assertEqual((await run.command()).basis.frame.seq, 10)
        self.assertFalse(turn.cancelled)
        turn.settle()
        turn.emit(1, "new")
        self.assertEqual((await run.command()).basis.frame.seq, 11)
        self.assertTrue(run.h.commands.empty())

    async def test_click_feedback_survives_busy_cancel_and_capture_direction(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0, "one")
        turn.emit(0, "two")
        one, two = await run.command(), await run.command()
        run.source.send(observe(11))
        text, _, _ = await turn.added.get()
        self.assertEqual(text.splitlines(), ["#1 click pending", "#2 click pending",
                                             "[Screen seq=11 captured_ms=0]"])
        turn.reject_once = True
        turn.settle()
        run.actions.record(Receipt(SCOPE, one.action_id, 0, "completed", 15))
        run.source.send(observe(12))
        await until(lambda: not turn.reject_once)
        run.source.send(observe(13))
        text, _, _ = await turn.added.get()
        self.assertEqual(text.count("#1"), 1)
        self.assertIn("#1 click completed (0.0 ms after capture)", text)
        self.assertIn("#2 click pending", text)
        turn.settle()
        run.actions.record(Receipt(SCOPE, two.action_id, 0, "partial", None))
        run.source.send(observe(16))
        text, _, _ = await turn.added.get()
        self.assertIn("#1 click completed (0.0 ms before capture)", text)
        self.assertIn("#2 click partial", text)
        await run.h.control(Control(SCOPE, 1, "cancel"))
        second = await run.start(20)
        self.assertIn("#1 click completed (0.0 ms before capture)", str(second.messages[-1]))
        self.assertIn("#2 click partial", str(second.messages[-1]))
        self.assertTrue(run.h.commands.empty())

    async def test_pause_preserves_caption_offsets_and_revoke_is_terminal(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0, "s", "say", "delta", 0, "A", None, "say")
        self.assertEqual(json.loads((await run.command()).payload_json)["text"], "A")
        await run.h.control(Control(SCOPE, 1, "pause"))
        turn.emit(0, "s", "say", "commit", 1, "B", '{"text":"AB"}', "say")
        self.assertEqual(json.loads((await run.command()).payload_json)["text"], "B")
        await run.h.control(Control(SCOPE, 1, "revoke"))
        await run.h.control(Control(SCOPE, 2, "resume"))
        await asyncio.wait_for(run.task, 2)
        self.assertTrue(turn.cancelled and run.h.revoked)

    async def test_grant_restricts_tools_and_content(self):
        for flag, expected in [("input", Overlay), ("overlay", Action)]:
            run = Run(self, grant=replace(GRANT, **{flag: False}))
            turn = await run.start()
            turn.emit(0)
            turn.content(0, "text")
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertIsInstance(await run.command(), expected)
            self.assertTrue(run.h.commands.empty())
            await run.close()
