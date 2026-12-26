"""Daily long-context policy with real Harness scheduling and controlled model streams."""

import asyncio
from dataclasses import replace
import json
import unittest

from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.journal import Summary, Round
from server.memory.window import Forecast, LongContext, K
from shared.events import Control

from tests.server.fakes import GRANT, SCOPE, MockEngine, Pipe, mock_bridge, observe, words
from tests.server.test_live import OPTIONS, until


SUMMARY = "Continue the same session. The last action is pending visual confirmation."


class WindowChecks(unittest.TestCase):
    def test_absolute_counts_pressure_reset_and_cooldown(self):
        now = [0]
        forecast = Forecast(LongContext(), clock=lambda: now[0])
        self.assertFalse(forecast.due(1, 319 * K))
        now[0] = 10
        self.assertFalse(forecast.due(2, 319 * K))
        self.assertEqual(forecast.rate, 0)
        self.assertFalse(forecast.due(2, 900 * K))  # stale usage
        now[0] = 11
        self.assertTrue(forecast.due(3, 383 * K))
        self.assertTrue(320 * K <= forecast.trigger < 384 * K)
        self.assertTrue(forecast.retry_at_risk)
        self.assertEqual(forecast.pressure, "warning")
        self.assertFalse(forecast.permits(65 * K, initial=True))
        self.assertFalse(forecast.permits(321 * K))
        now[0] = 12
        self.assertTrue(forecast.due(4, 512 * K))
        self.assertTrue(forecast.permits(384 * K))
        for step in range(4, 9):
            forecast.promote(step, 80.0)
        self.assertEqual((forecast.rate, forecast.seconds), (0, 100))
        self.assertFalse(forecast.due(9, 384 * K))
        self.assertTrue(forecast.due(10, 512 * K))

    def test_bad_limits_and_bad_summaries(self):
        for options in ({"timeout": float("nan")}, {"pin": 0}, {"keep": True}, {"prefill_import": 1},
                        {"summary_words": 0},
                        {"threshold": 200 * K}, {"reserve": 960 * K}):
            with self.assertRaises(ValueError):
                LongContext(**options)
        records = [Round(1, 2, "", ("one", "two")), Round(2, 3, "", ("three",))]
        for bad in ("", "*", "!" * 50, SUMMARY + "<tool_call>", SUMMARY + "[TASK=DONE]"):
            with self.assertRaises(ValueError):
                Summary().advance(records, bad, LongContext())
        with self.assertRaises(ValueError):
            Summary().advance(records, SUMMARY, LongContext(max_summary_bytes=32))
        item = Summary().advance(records, SUMMARY, LongContext(pin=2))
        self.assertEqual(item.pinned, ("two", "three"))
        self.assertEqual(json.loads(item.body)["notes"], SUMMARY)


class Continuous(unittest.IsolatedAsyncioTestCase):
    def setup_run(self, *, policy=None, model="qwen4", separate=True, instruction=None):
        self.fg = MockEngine(model)
        self.bg = MockEngine(model) if separate else self.fg
        if separate:
            self.bg.counter = 100
        self.clock = 0.0
        self.memory = ContinuousHistory(SCOPE, self.fg, OPTIONS, background=self.bg,
                                        policy=policy or LongContext(keep=1), clock=lambda: self.clock)
        self.h = LiveHarness(GRANT, self.fg.capabilities, Desktop(SCOPE, protocol=Structured()),
                             self.memory, bridge_factory=mock_bridge, instruction=instruction)
        self.source = Pipe()
        self.session = self.fg.session(OPTIONS)
        self.job = asyncio.create_task(self.consume())
        self.addAsyncCleanup(self.close)

    async def consume(self):
        async for _ in self.h.run(self.session, self.source()):
            pass

    async def close(self):
        if not self.job.done():
            await self.h.control(Control(SCOPE, self.h.generation + 1, "revoke"))
        await asyncio.wait_for(self.job, 2)

    async def launch(self, seq, phrase, engine=None):
        self.clock += 2
        self.source.send(observe(seq, words(1, phrase, uid=str(seq))))
        return await (engine or self.fg).started.get()

    async def finish(self, turn, prompt=390 * K):
        step = self.memory.step
        turn.emit(0)
        await asyncio.wait_for(self.h.commands.get(), 2)
        turn.end(context_tokens=prompt + 1)
        await until(lambda: self.memory.step > step)

    async def trigger(self):
        await self.finish(await self.launch(10, "initial task"))
        self.assertIsNone(self.memory.job)
        await self.finish(await self.launch(11, "correction"))
        return await self.bg.started.get()

    async def summary(self):
        request = await self.trigger()
        self.assertIsNot(request.session, self.session)
        self.assertEqual(request.tools, [])
        self.assertIn("initial task", str(request.messages))
        self.assertNotIn("correction\"", str(request.messages))
        request.content(0, SUMMARY)
        request.end()
        return await self.bg.started.get()

    async def test_lower_trigger_waits_for_prompt_then_compacts_and_promotes(self):
        self.setup_run(policy=LongContext(keep=1).with_threshold(64 * K))
        await self.finish(await self.launch(10, "original"), prompt=63 * K)
        await self.finish(await self.launch(11, "before"), prompt=64 * K - 1)
        self.assertIsNone(self.memory.job)
        await self.finish(await self.launch(12, "at threshold"), prompt=64 * K)
        summary = await asyncio.wait_for(self.bg.started.get(), 2)
        self.assertEqual(self.memory.window.trigger, 64 * K)
        self.assertIs(self.h.session, self.session)
        summary.content(0, SUMMARY)
        summary.end()
        warm = await asyncio.wait_for(self.bg.started.get(), 2)
        warm.content(0, "OK")
        warm.end(context_tokens=12 * K)
        await asyncio.wait_for(self.memory.job, 2)
        live = await asyncio.wait_for(self.launch(13, "after", self.bg), 2)
        self.assertIs(live.session, warm.session)
        live.content(0, "ready")
        await until(lambda: self.memory.generation == 1)
        live.end(context_tokens=13 * K)

    async def test_async_summary_catchup_and_single_live_resume(self):
        self.setup_run()
        summary = await self.trigger()
        await self.finish(await self.launch(12, "new during summary"))
        summary.content(0, SUMMARY)
        summary.end()
        warm = await self.bg.started.get()
        self.assertIsNot(warm.session, summary.session)
        self.assertEqual(warm.seq, 11)
        self.assertEqual(warm.messages[0], {"role": "system", "content": self.memory.instruction})
        self.assertNotIn("Codex agent", str(warm.messages[1:]))
        self.assertNotIn("Codex agent", str(summary.messages))
        self.assertIn("[Screen seq=11 captured_ms=0]", str(warm.messages[1:]))
        self.assertIn("latest_confirmed", str(warm.messages))
        self.assertIn("Stay on standby", str(warm.messages))
        self.assertIn("correction", str(warm.messages))
        self.assertNotIn("new during summary", str(warm.messages))
        self.assertIn("update_plan", str(warm.tools))
        warm.content(0, "OK")
        warm.end()
        catch = await self.bg.started.get()
        self.assertEqual(catch.mode, "resume")
        self.assertEqual(catch.seq, 12)
        self.assertIn("new during summary", catch.messages[0])
        await self.finish(await self.launch(13, "while catching up"))
        catch.content(0, "OK.")
        catch.end()
        last = await self.bg.started.get()
        self.assertEqual(last.seq, 13)
        self.assertNotIn("new during summary", last.messages[0])
        self.assertIn("while catching up", last.messages[0])
        last.content(0, "OK")
        last.end()
        await self.memory.job
        self.assertIs(self.h.session, self.session)
        live = await self.launch(14, "current", self.bg)
        self.assertEqual(live.seq, 14)
        self.assertIs(live.session, warm.session)
        self.assertEqual(live.messages[0].count("current\""), 1)
        self.assertIn("Live resume", live.messages[0])
        self.assertIs(self.memory.foreground, self.fg)
        live.content(0, "ready")
        await until(lambda: self.memory.generation == 1)
        self.assertEqual((await self.h.commands.get())[1].kind, "caption")
        self.assertIs(self.memory.foreground, self.bg)
        self.assertIs(self.memory.background, self.fg)
        self.assertTrue(self.h.commands.empty())
        self.assertEqual(self.memory.summary.pinned, ("initial task",))
        self.assertEqual(self.memory.generation, 1)
        self.assertEqual([e.phase for e in self.memory.events],
                         ["trigger", "summary", "import", "catch_up", "catch_up", "ready", "activated"])
        self.assertEqual([e.image.seq for e in self.memory.entries if e.image], [11, 12, 13, 14])

    async def test_prefill_import_catches_up_then_waits_for_live_token(self):
        self.setup_run(policy=LongContext(keep=1, prefill_import=True, summary_words=200))
        summary = await self.trigger()
        self.assertIn("under 200 words", str(summary.messages))
        await self.finish(await self.launch(12, "late feedback"))
        summary.content(0, SUMMARY)
        summary.end()
        await self.memory.job
        ready = self.memory.job.result()
        self.assertEqual(ready.cursor, 3)
        self.assertTrue(self.bg.started.queue.empty())
        self.assertEqual([x.seq for x in ready.session.images], [11, 12])
        live = await self.launch(14, "fresh instruction", self.bg)
        self.assertEqual(live.mode, "prepared")
        self.assertEqual([x.seq for x in live.images], [11, 12, 14])
        self.assertEqual(str(live.messages).count("late feedback"), 1)
        self.assertEqual(str(live.messages).count("fresh instruction"), 1)
        self.assertNotIn("Reply only OK", str(live.messages))
        self.assertIs(self.h.session, self.session)
        live.content(0, "ready")
        await until(lambda: self.memory.generation == 1)
        self.assertIs(self.h.session, ready.session)

    async def test_prefill_import_rejects_wrong_frame_or_budget(self):
        self.setup_run(policy=LongContext(keep=1, prefill_import=True))
        summary = await self.trigger()
        summary.content(0, SUMMARY)
        summary.end()
        await self.memory.job
        ready = self.memory.job.result()
        with self.assertRaisesRegex(ValueError, "source frame"):
            self.memory._verified(ready.ref, 10, 99)
        with self.assertRaisesRegex(ValueError, "savings"):
            self.memory._verified(ready.ref, 500 * K, ready.ref.frame_seq)
        original = ready.session.catch_up

        async def invalid(*args, **kwargs):
            return replace(await original(*args, **kwargs), prompt_tokens=500 * K)

        ready.session.catch_up = invalid
        live = await self.launch(12, "still active")
        self.assertIs(live.session, self.session)
        self.assertTrue(self.bg.started.queue.empty())

    async def test_single_rank_independent_sessions_and_one_tail(self):
        self.setup_run(model="deepseek", separate=False)
        warm = await self.summary()
        current = await self.launch(12, "carry once")
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        await self.finish(current)
        live = await self.launch(13, "next")
        self.assertIsNot(live.session, current.session)
        self.assertIs(live.session, warm.session)
        self.assertIn("Last historical turn", live.messages[0])
        self.assertEqual(live.messages[0].count("carry once"), 1)
        self.assertEqual(len(self.fg.sessions), 3)

    async def test_failed_first_output_keeps_the_old_cli_and_does_not_repeat_input(self):
        self.setup_run()
        warm = await self.summary()
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        agent = self.h.agent
        live = await self.launch(12, "new", self.bg)
        self.assertIs(self.h.session, self.session)
        live.end(reason="cancelled")
        fallback = await self.fg.started.get()
        self.assertIs(self.h.agent, agent)
        self.assertIs(fallback.session, self.session)
        self.assertEqual(fallback.seq, 12)
        self.assertTrue(self.h.commands.empty())
        await self.finish(fallback)

    async def test_first_decode_opens_append_before_any_public_event(self):
        self.setup_run(policy=LongContext(keep=1, handoff_timeout=.15))
        warm = await self.summary()
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        live = await self.launch(12, "new", self.bg)
        live.decoded.set()
        await until(lambda: self.h.session is live.session)
        self.source.send(observe(13, words(1, "during thinking", uid="13")))
        text, image, _ = await live.added.get()
        self.assertIn("during thinking", text)
        self.assertEqual(image.seq, 13)
        self.assertTrue(self.h.commands.empty())
        live.settle()
        live.emit(1)
        _, action = await self.h.commands.get()
        self.assertEqual(action.basis.frame.seq, 13)
        self.assertTrue(self.fg.started.queue.empty())

    async def test_no_ok_no_cutover(self):
        self.setup_run()
        warm = await self.summary()
        warm.content(0, "looks good")
        warm.end()
        await until(lambda: self.memory.job.done())
        self.assertIs((await self.launch(12, "continue")).session, self.session)
        self.assertIn("acknowledge", self.memory.failure)
        self.assertTrue(self.h.commands.empty())

    async def test_model_connections_follow_ownership_without_waiting_to_switch(self):
        self.setup_run()
        closed = []
        release = asyncio.Event()

        def track(session, wait=False):
            async def close():
                closed.append(session)
                if wait:
                    await release.wait()
            session.close = close

        track(self.session, wait=True)
        try:
            summary = await self.trigger()
            track(summary.session)
            summary.content(0, SUMMARY)
            summary.end()
            warm = await self.bg.started.get()
            track(warm.session)
            warm.content(0, "OK")
            warm.end()
            await self.memory.job
            live = await self.launch(12, "new", self.bg)
            self.assertNotIn(self.session, closed)
            live.content(0, "ready")
            await until(lambda: self.session in closed)
            self.assertEqual(closed, [summary.session, self.session])
            self.assertIs(live.session, warm.session)
        finally:
            release.set()
        await self.close()
        self.assertEqual(closed, [summary.session, self.session, warm.session])
        self.assertEqual(self.memory.close_errors, 0)

    async def test_failed_candidate_releases_only_its_link(self):
        self.setup_run()
        warm = await self.summary()
        closed = []

        async def close():
            closed.append(warm.session)
            raise OSError("already gone")

        warm.session.close = close
        warm.end()
        await until(lambda: self.memory.job.done())
        self.assertIs((await self.launch(12, "more")).session, self.session)
        await until(lambda: self.memory.close_errors == 1)
        self.assertEqual(closed, [warm.session])

    async def test_background_call_is_never_dispatched(self):
        self.setup_run()
        warm = await self.summary()
        warm.emit(0)
        warm.end()
        await until(lambda: self.memory.job.done())
        self.assertIs((await self.launch(12, "continue")).session, self.session)
        self.assertIn("background tool", self.memory.failure)
        self.assertTrue(self.h.commands.empty())

    async def test_insufficient_savings_and_stale_snapshot(self):
        self.setup_run()
        warm = await self.summary()
        warm.content(0, "OK")
        warm.end(context_tokens=65 * K)
        await until(lambda: self.memory.job.done())
        self.assertIs((await self.launch(12, "continue")).session, self.session)
        self.assertIn("savings", self.memory.failure)

    async def test_ready_candidate_expires_before_activation(self):
        self.setup_run()
        warm = await self.summary()
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        self.clock += self.memory.policy.timeout
        self.assertIs((await self.launch(12, "continue")).session, self.session)
        self.assertEqual(self.memory.failure, "timeout")

    async def test_lag_cancels_work_and_keeps_the_original(self):
        self.setup_run(policy=LongContext(keep=1, max_lag=1))
        summary = await self.trigger()
        await self.finish(await self.launch(12, "follow"))
        await self.finish(await self.launch(13, "further"))
        await until(lambda: summary.cancelled)
        self.assertIs((await self.launch(14, "continue")).session, self.session)
        self.assertEqual(self.memory.failure, "lag")

    async def test_generation_cancel_releases_candidate(self):
        self.setup_run()
        warm = await self.summary()
        await self.h.control(Control(SCOPE, 1, "cancel"))
        self.assertTrue(warm.cancelled)
        self.assertIsNone(self.memory.job)
        self.assertIs((await self.launch(12, "new")).session, self.session)

    def test_reject_mixed_model_routes(self):
        with self.assertRaises(ValueError):
            ContinuousHistory(SCOPE, MockEngine(), OPTIONS, background=MockEngine("deepseek"))

    async def test_idle_ready_candidate_expires_without_next_request(self):
        self.setup_run(policy=LongContext(keep=1, timeout=.25))
        warm = await self.summary()
        retired = asyncio.Event()

        async def close():
            retired.set()

        warm.session.close = close
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        self.assertFalse(retired.is_set())
        await asyncio.wait_for(retired.wait(), 1)
        self.assertEqual(self.memory.failure, "timeout")
        self.assertIsNone(self.h.sessions.standby)
        self.assertIsNone(self.memory.job)
        self.assertIs(self.h.session, self.session)
        self.assertFalse(self.h.failures)

    async def test_missing_usage_defers_switch_but_continues_background_catchup(self):
        self.setup_run()
        warm = await self.summary()
        live = await self.launch(12, "captured before ready")
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        # This request has no usable context count. It cannot prove that a swap saves space.
        await self.finish(live, prompt=0)
        self.assertTrue(self.memory.feedback_pending)
        catch = await asyncio.wait_for(self.bg.started.get(), .5)
        self.assertIn("captured before ready", catch.messages[0])
        self.assertIs(self.h.session, self.session)
        catch.content(0, "OK")
        catch.end()
        await self.memory.job
        await self.finish(await self.launch(13, "last tail"))
        next_turn = await self.launch(14, "new input", self.bg)
        self.assertIs(next_turn.session, warm.session)
        self.assertEqual(next_turn.messages[0].count("last tail"), 1)
        self.assertNotIn("captured before ready", next_turn.messages[0])

    async def test_second_cycle_uses_only_new_records_and_reverses_ownership(self):
        self.setup_run(policy=LongContext(keep=1, cooldown=2))
        first = await self.summary()
        first.content(0, "OK")
        first.end()
        await self.memory.job
        await self.finish(await self.launch(12, "next correction", self.bg))
        await self.finish(await self.launch(13, "second recent", self.bg))
        second = await asyncio.wait_for(self.fg.started.get(), 1)
        request = str(second.messages)
        self.assertIn(SUMMARY, request)
        self.assertIn("next correction", request)
        self.assertNotIn("second recent", request)
        self.assertNotIn('"turn":1,', request)
        second.content(0, "The other active work is still pending confirmation after the first change.")
        second.end()
        warm = await self.fg.started.get()
        self.assertIn("second recent", str(warm.messages))
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        live = await self.launch(14, "new turn", self.fg)
        self.assertIs(live.session, warm.session)
        live.content(0, "ready")
        await until(lambda: self.memory.generation == 2)
        self.assertIs(self.memory.foreground, self.fg)
        self.assertEqual(self.memory.generation, 2)
        self.assertEqual(self.memory.summary.through, 3)
        self.assertEqual(self.memory.summary.pinned, ("initial task", "correction", "next correction"))

    async def test_retry_keeps_original_task_separate_from_rolling_confirmations(self):
        self.setup_run(policy=LongContext(keep=1, pin=2), instruction="Keep the original file")
        rejected = await self.summary()
        for seq in range(12, 16):
            await self.finish(await self.launch(seq, f"edit-{seq}"))
        rejected.emit(0)
        rejected.end()
        await until(lambda: self.memory.job.done())
        self.assertTrue(self.h.commands.empty())
        retry = await self.launch(16, "newest")
        self.assertIs(retry.session, self.session)
        await self.finish(retry)
        request = await self.bg.started.get()
        request.content(0, SUMMARY)
        request.end()
        warm = await self.bg.started.get()
        text = warm.messages[-1]["content"][-1]["text"]
        self.assertIn('"opening":"Keep the original file"', text)
        self.assertNotIn("Keep the original file", warm.messages[0]["content"])
        self.assertIn('"original_task":"initial task"', text)
        self.assertIn('"latest_confirmed":["edit-14","edit-15"]', text)
        warm.content(0, "OK")
        warm.end()
        await self.memory.job
        current = await self.launch(17, "recall", self.bg)
        self.assertIs(current.session, warm.session)
        current.content(0, "ready")
        await until(lambda: self.memory.foreground is self.bg)
        self.assertEqual((await self.h.commands.get())[1].kind, "caption")
        task, summary = self.memory.entries[0].text.splitlines()
        self.assertEqual(json.loads(task)["opening"], "Keep the original file")
        self.assertEqual(json.loads(task)["original_task"], "initial task")
        self.assertEqual(json.loads(summary)["latest_confirmed"], ["edit-14", "edit-15"])
        self.assertEqual([e.phase for e in self.memory.events].count("discard"), 1)
        self.assertTrue(self.h.commands.empty())
        self.assertEqual(self.memory.summary.through, 6)
