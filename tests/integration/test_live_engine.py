"""Run the real Harness, LocalEngine and adapters together with a CPU-only token source.

The tokenizer, complete-call decoder, pixels and vLLM transport are synthetic.
These tests cover dispatch and lifecycle, not model accuracy or GPU behaviour.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
import unittest

from inference.api import Finished, SessionOptions
from inference.models import Model
from inference.service import LocalEngine
from inference.vllm_backend.engine import VLLM
from inference.vllm_backend.feature_refs import RankImages
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.codex.transport import CLI
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.history import Compression, History, pack
from server.memory.window import LongContext
from server.observation.live import Cadence, Latest
from server.runtime.live import LiveRuntime
from shared.events import Action, Audio, Control, Overlay, Receipt
from tests.engine.test_features import ProcessorOnly, Renderer, request as feature_request
from tests.integration.model_stream import Script, transport
from tests.server.fakes import GRANT, SCOPE, Peer, Pipe, mock_bridge, observe, words
from tests.server.test_live import until
from tests.server.test_runtime import ASR, decode


class Running:
    def __init__(self, script, policy, protocol, *, background=None, **kwargs):
        self.engine = LocalEngine(VLLM(script.model, script, 1), defaults=SessionOptions(seed=17))
        opts = SessionOptions(thinking=77, top_p=0.7)
        self.history = (ContinuousHistory(SCOPE, self.engine, opts, background=background, policy=policy)
                        if background else History(SCOPE, self.engine, opts, policy))
        self.actions = Desktop(SCOPE, protocol=protocol)
        self.harness = LiveHarness(GRANT, self.engine.capabilities, self.actions, self.history, **kwargs)
        self.session = self.engine.session(opts)
        self.source = Pipe()
        self.ends = asyncio.Queue()

    async def consume(self):
        async for event in self.harness.run(self.session, self.source()):
            if isinstance(event, Finished):
                self.ends.put_nowait(event)

    async def command(self):
        generation, command = await self.harness.commands.get()
        assert self.harness.deliverable(generation, command)
        return command


class LiveEngineTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def running(self, model, policy=None, *, protocol=None):
        async with transport(model) as script:
            run = Running(script, policy, protocol, bridge_factory=mock_bridge)
            async with asyncio.TaskGroup() as group:
                task = group.create_task(run.consume())
                try:
                    yield run, script
                finally:
                    if not task.done():
                        await run.harness.control(Control(SCOPE, 1, "revoke"))

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_real_cli_early_action_plan_rejection_and_ordered_resume(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with transport(model, timeout=32) as backend, asyncio.TaskGroup() as tasks:
                    if model is Model.QWEN:
                        backend.mm_processor_cache = ProcessorOnly()
                    run = Running(backend, None, None, cli=cli)
                    state = run.session.options.render_state
                    if model is Model.QWEN:
                        self.addCleanup(state.refs.directory.cleanup)
                        backend.render_cmpl_async = Renderer(state.pad)
                        rank = RankImages(0)
                    else:
                        self.assertIsNone(state)
                    task = tasks.create_task(run.consume())
                    run.source.send(observe(10, words(0, "Check the target.")))
                    first = "".join(backend.desktop("move(10,20);click(10,20)"))
                    denied = "".join(backend.desktop("key('F10')"))
                    backend.send("</think>" + backend.plan() + first)
                    command = await run.command()
                    self.assertEqual(command.name, "sequence")
                    self.assertFalse(run.harness.turn.closed)
                    backend.send(denied, "eos")
                    result = await run.ends.get()
                    self.assertEqual(len(result.committed_calls), 3)
                    messages, images = pack(run.history.entries)
                    self.assertEqual([m["role"] for m in messages],
                                     ["user", "assistant", "tool", "tool", "tool"])
                    calls = messages[1]["tool_calls"]
                    self.assertEqual(tuple(c["id"] for c in calls), result.committed_calls)
                    self.assertIn("move(10,20)", calls[1]["function"]["arguments"])
                    self.assertEqual(tuple(m["tool_call_id"] for m in messages[2:]), result.committed_calls)
                    self.assertEqual([m["content"] for m in messages[2:]],
                                     ["Plan updated", "", "Rejected by Harness (unknown key)"])
                    self.assertEqual([im.seq for im in images], [10])
                    self.assertIsNotNone(run.harness.history)
                    if state:
                        original = feature_request(state, backend.inputs[0].prompt)
                        rank.hydrate(original, state.transport()["skydivelight_features"])
                    run.source.send(observe(11, words(1, "next", uid="next")))
                    backend.send("</think>", "eos")
                    await run.ends.get()
                    self.assertEqual(len(backend.inputs), 2)
                    if state:
                        repeated = feature_request(state, backend.inputs[1].prompt)
                        self.assertEqual(state.stats["references"], 1)
                        self.assertIsNone(repeated.mm_features[0].data)
                        self.assertIsNotNone(repeated.mm_features[1].data)
                        rank.hydrate(repeated, state.transport()["skydivelight_features"])
                        self.assertEqual(original.mm_features[0], repeated.mm_features[0])
                    ids, resumed = (i.prompt["prompt_token_ids"] for i in backend.inputs)
                    self.assertEqual(resumed[:len(ids)], ids)
                    suffix = backend.tokenizer.decode(resumed[len(ids):], skip_special_tokens=False)
                    self.assertIn("move(10,20)", suffix)
                    self.assertIn("[Plan updated][][Rejected by Harness (unknown key)]", suffix)
                    self.assertLess(suffix.index("Rejected by Harness"), suffix.index("next"))
                    self.assertIn("step 1 move(10,20) / step 2 click(10,20) dispatching (device receipt pending)", suffix)
                    self.assertIn("input not sent (unknown key)", suffix)
                    self.assertIn(command.action_id, run.actions.pending)
                    self.assertTrue(run.harness.commands.empty())
                    run.source.send(None)
                    await task

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_real_cli_renews_on_task_end_and_preserves_the_grant(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        async with transport(Model.QWEN, timeout=32) as backend, asyncio.TaskGroup() as tasks:
            run = Running(backend, None, None, cli=cli)
            task = tasks.create_task(run.consume())
            run.source.send(observe(10, words(1, "check", "draft")))
            backend.send("</think>Report\n[TASK=DONE]", "eos")
            first = await run.ends.get()
            self.assertEqual(run.harness.terminals[-1].request_id, first.request_id)
            self.assertEqual(json.loads((await run.command()).payload_json)["text"], "Report")
            run.source.send(observe(11, words(2, "late final")))
            backend.send("</think>" + backend.plan(), "eos")
            self.assertEqual(len((await run.ends.get()).committed_calls), 1)
            ids = backend.inputs[-1].prompt["prompt_token_ids"]
            prompt = backend.tokenizer.decode(ids, skip_special_tokens=False)
            self.assertEqual(prompt.count("late final"), 1)
            self.assertIn("previous task ended", prompt)
            self.assertEqual(run.history.entries[-1].text, "Plan updated")
            run.source.send(observe(12))
            backend.send("</think>Plain reply", "eos")
            unmarked = await run.ends.get()
            self.assertEqual(unmarked.committed_calls, ())
            self.assertEqual(json.loads((await run.command()).payload_json)["text"], "Plain reply")
            self.assertEqual(run.harness.tool_results, ())
            self.assertEqual(run.harness.agent.bridge.exchanges[-1].error, True)
            run.source.send(observe(13))
            backend.send("</think>" + backend.plan(), "eos")
            await run.ends.get()
            ids = backend.inputs[-1].prompt["prompt_token_ids"]
            next_prompt = backend.tokenizer.decode(ids, skip_special_tokens=False)
            self.assertEqual(next_prompt.count("missing tool call or task status"), 1)
            self.assertFalse(run.harness.revoked)
            self.assertTrue(run.harness.commands.empty())
            run.source.send(None)
            await task

    async def test_runtime_speech_then_early_frame_while_device_is_busy(self):
        for model in Model:
            with self.subTest(model=model):
                async with transport(model) as backend, asyncio.TaskGroup() as group:
                    engine = LocalEngine(VLLM(model, backend, 1))
                    history = History(SCOPE, engine, SessionOptions())
                    peer, desktop = Peer(), Desktop(SCOPE, protocol=Structured())
                    h = LiveHarness(GRANT, engine.capabilities, desktop, history, bridge_factory=mock_bridge)
                    task = group.create_task(LiveRuntime(Cadence(10, True)).serve(
                        GRANT, peer, harness=h, observer=Latest(SCOPE, decode),
                        speech=ASR()))
                    peer.send_frame(10)
                    backend.send("</think>ready")
                    self.assertIsInstance(await peer.commands.get(), Overlay)
                    peer.audio.send(Audio(SCOPE, 1, 0, 1, b"change target"))
                    await until(lambda: bool(h.inbox.speech))
                    peer.send_frame(11)
                    backend.send("append", "cut", "</think>ok")
                    click = await peer.commands.get()
                    self.assertEqual((click.basis.frame.seq, click.basis.revision), (10, 0))
                    self.assertIsInstance(await peer.commands.get(), Overlay)
                    peer.send_frame(12)
                    await until(lambda: peer.video.queue.empty())
                    backend.send("eos", "</think>" + backend.click)
                    following = await peer.commands.get()
                    self.assertEqual(following.basis.frame.seq, 12)
                    self.assertNotEqual(following.basis.request_id, click.basis.request_id)
                    self.assertIn(click.action_id, desktop.pending)
                    # Frame 12 can also be offered before the previous turn settles.
                    # Check the precise revision carrying the user's change, exactly once.
                    self.assertEqual([(request, rev, status, utterance.text)
                                      for request, rev, status, item in h.dispositions
                                      for utterance in item.speech],
                                     [(click.basis.request_id, 1, "applied", "change target")])
                    peer.events.send(Receipt(SCOPE, click.action_id, 0, "partial", None))
                    await until(lambda: click.action_id not in desktop.pending)
                    peer.events.send(Control(SCOPE, 1, "revoke"))
                    await task
                    self.assertTrue(peer.closed and h.revoked)
                    self.assertFalse(desktop.pending)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_continuous_model_import_while_real_cli_actions_continue(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        policy = LongContext(limit=16000, reserve=1000, threshold=5000, warning=4000,
                             high=8000, target=3100, ideal=3300, handover=4000, emergency=4500,
                             gap=500, min_saved=500, keep=1)
        for model in Model:
            with self.subTest(model=model):
                async with transport(model, timeout=32) as fg, asyncio.TaskGroup() as tasks:
                    bg = Script(model)
                    worker = LocalEngine(VLLM(model, bg, 1), defaults=SessionOptions(seed=17))
                    run = Running(fg, policy, None, cli=cli, background=worker)
                    task = tasks.create_task(run.consume())
                    cmd = "".join(fg.desktop("key('Left')"))
                    # A large provisional input should be represented by the summary,
                    # not retained as an instruction after the confirmed correction.
                    for seq, speech in [(10, words(1, "x" * 5500, "draft")),
                                        (11, words(2, "check only")),
                                        (12, words(1, "during", uid="second"))]:
                        run.source.send(observe(seq, speech))
                        fg.send("</think>" + cmd, "eos")
                        self.assertEqual((await run.command()).basis.frame.seq, seq)
                        await run.ends.get()
                        if seq == 11:
                            await until(lambda: len(bg.inputs) == 1)
                    original_cli = run.harness.agent.bridge
                    self.assertEqual(len(original_cli.exchanges), 3)
                    bg.send("</think>Keep following the latest confirmed instructions. No visual proof yet.",
                            "eos", "</think>OK", "eos", "</think>OK", "eos")
                    ready = await run.history.job
                    self.assertEqual(ready.cursor, 3)
                    self.assertEqual(len(bg.inputs), 3)
                    for request, seq in zip(bg.inputs, (11, 11, 12), strict=True):
                        generated = bg.tokenizer.decode(request.prompt["prompt_token_ids"],
                                                        skip_special_tokens=False)
                        self.assertIn(f"[Screen seq={seq} captured_ms=0]", generated)
                    salt = lambda request: request.prompt["cache_salt"]
                    self.assertNotEqual(salt(fg.inputs[0]), salt(bg.inputs[0]))
                    self.assertNotEqual(salt(bg.inputs[0]), salt(bg.inputs[1]))
                    self.assertEqual(salt(bg.inputs[1]), salt(bg.inputs[2]))
                    self.assertTrue(run.harness.commands.empty())
                    run.source.send(observe(13, words(1, "after handoff", uid="third")))
                    bg.send("</think>" + cmd, "eos")
                    self.assertEqual((await run.command()).basis.frame.seq, 13)
                    await run.ends.get()
                    self.assertEqual(run.history.generation, 1)
                    self.assertEqual(salt(bg.inputs[-1]), salt(bg.inputs[1]))
                    ids = bg.inputs[-1].prompt["prompt_token_ids"]
                    prompt = bg.tokenizer.decode(ids, skip_special_tokens=False)
                    self.assertIn("after handoff", prompt)
                    self.assertIn("[Screen seq=13 captured_ms=0]", prompt)
                    self.assertIn("check only", prompt)
                    self.assertNotIn("x" * 500, prompt)
                    self.assertIsNot(run.harness.agent.bridge, original_cli)
                    self.assertEqual(len(original_cli.exchanges), 3)
                    self.assertEqual(len(run.harness.agent.bridge.exchanges), 1)
                    self.assertTrue(run.harness.commands.empty())
                    run.source.send(None)
                    await task

    async def test_final_parse_disagrees_after_early_dispatch_no_replay_or_resume(self):
        for model in Model:
            with self.subTest(model=model):
                async with transport(model) as backend:
                    run = Running(backend, None, Structured(), bridge_factory=mock_bridge)
                    task = asyncio.create_task(run.consume())
                    run.source.send(observe(10))
                    backend.send("</think>" + backend.click)
                    command = await run.command()
                    # Only the independent final parse changes. The original click was delivered.
                    backend.native_calls[backend.click] = ("click", {"x": 101, "y": 20})
                    backend.send("eos")
                    with self.assertRaises(ExceptionGroup) as caught:
                        await task
                    self.assertIn("differ", str(caught.exception.exceptions[0]))
                    failure, = run.harness.failures
                    self.assertEqual(failure.stage, "generation")
                    self.assertEqual(failure.published, (command.basis.request_id + "/0",))
                    self.assertTrue(run.harness.commands.empty())
                    self.assertTrue(run.ends.empty())
                    self.assertIsNone(run.harness.history)
                    self.assertEqual(len(backend.inputs), 1)

    async def test_basis_and_unicode_without_waiting_for_execution(self):
        for model in Model:
            with self.subTest(model=model):
                async with self.running(model, protocol=Structured()) as (run, backend):
                    start, end = backend.literal("type", "你", "好")
                    say = backend.literal("say", "O", "K")
                    run.source.send(observe(10, words(0, "click", "draft")))
                    backend.send("</think>ready")
                    self.assertIsInstance(await run.command(), Overlay)
                    run.source.send(observe(11, words(1, "change", "correction")))
                    backend.send("append", "cut", "</think>" + start)
                    click = await run.command()
                    self.assertIsInstance(click, Action)
                    self.assertEqual(click.name, "click")
                    self.assertEqual((click.basis.frame.seq, click.basis.revision), (10, 0))
                    self.assertEqual(json.loads(click.arguments_json), {"x": 20, "y": 60})
                    first = await run.command()
                    self.assertEqual((first.name, first.basis.frame.seq, first.basis.revision),
                                     ("type", 11, 1))
                    self.assertEqual(json.loads(first.arguments_json), {"text": "你"})
                    backend.send(end, *say, "eos")
                    last = await run.command()
                    self.assertEqual(json.loads(last.arguments_json), {"text": "好"})
                    captions = [await run.command(), await run.command()]
                    self.assertEqual([json.loads(c.payload_json)["text"] for c in captions],
                                     ["O", "K"])
                    result = await run.ends.get()
                    self.assertEqual([r.frame_seq for r in result.revisions], [10, 11])
                    self.assertEqual(len(result.committed_calls), 3)
                    self.assertEqual((result.options.seed, result.options.thinking), (17, 77))
                    self.assertTrue(run.harness.commands.empty())
                    self.assertIn(click.action_id, run.actions.pending)
                    run.actions.record(Receipt(SCOPE, click.action_id, 0, "completed", 12))
                    run.source.send(observe(None, words(2, "late final")))
                    backend.send("</think>" + backend.click, "eos")
                    following = await run.command()
                    self.assertEqual(following.basis.frame.seq, 11)
                    self.assertNotEqual(following.basis.request_id, click.basis.request_id)
                    self.assertIsNotNone((await run.ends.get()).history)
                    self.assertTrue(run.harness.commands.empty())

    async def test_candidate_never_dispatches_probe_or_replays_action(self):
        async def summarize(entries):
            return "First action submitted. Await the next instruction."

        policy = Compression(1, 1.0, summarize, lambda entries, summary: bool(summary))
        for model in Model:
            with self.subTest(model=model):
                async with self.running(model, policy, protocol=Structured()) as (run, backend):
                    run.source.send(observe(10, words(0, "click")))
                    backend.send("</think>" + backend.click, "eos")
                    await run.ends.get()
                    self.assertEqual((await run.command()).name, "click")
                    while run.history.job is None:
                        await asyncio.sleep(0)
                    await run.history.job
                    self.assertTrue(run.harness.commands.empty())
                    run.source.send(observe(11, words(1, "next")))
                    backend.send("</think>ok", "eos")
                    self.assertIsInstance(await run.command(), Overlay)
                    result = await run.ends.get()
                    self.assertEqual(result.committed_calls, ())
                    self.assertEqual(result.history.frame_seq, 11)
                    self.assertEqual(run.history.generation, 1)
                    self.assertTrue(run.harness.commands.empty())
                    salts = [item.prompt["cache_salt"] for item in backend.inputs]
                    self.assertNotEqual(salts[0], salts[-1])

    async def test_default_protocol_keeps_early_prefix_options(self):
        for model in Model:
            with self.subTest(model=model):
                async with self.running(model) as (run, backend):
                    run.source.send(observe(10, words(0, "type")))
                    start, end = backend.desktop(
                        'type("你', '好")')
                    backend.send("</think>" + start)
                    first = await run.command()
                    self.assertEqual(first.name, "type")
                    self.assertEqual(json.loads(first.arguments_json),
                                     {"delay_ms": 2, "text": "你"})
                    backend.send(end, "eos")
                    await run.ends.get()
                    self.assertEqual(run.harness.commands.qsize(), 1)
                    second = await run.command()
                    self.assertEqual(json.loads(second.arguments_json),
                                     {"delay_ms": 2, "text": "好"})

    async def test_default_protocol_decodes_pointer_sequence_on_original_view(self):
        for model in Model:
            with self.subTest(model=model):
                async with self.running(model) as (run, backend):
                    run.source.send(observe(10, words(0, "click")))
                    command = "".join(backend.desktop("move(10,20);click(10,20)"))
                    backend.send("</think>" + command, "eos")
                    result = await run.ends.get()
                    self.assertEqual(len(result.committed_calls), 1)
                    self.assertEqual(run.harness.commands.qsize(), 1)
                    action = await run.command()
                    self.assertEqual((action.name, action.basis.frame.seq), ("sequence", 10))
                    steps = json.loads(action.arguments_json)["steps"]
                    self.assertEqual([s["name"] for s in steps], ["mousemove", "click"])
                    self.assertEqual(steps[0]["arguments"], {"x": 20, "y": 60})
                    self.assertEqual(steps[1]["arguments"], {"x": 20, "y": 60})

    async def test_yield_with_buffered_eos_settles_the_turn(self):
        for model in Model:
            with self.subTest(model=model):
                async with self.running(model) as (run, backend):
                    run.source.send(observe(10, words(0, "wait")))
                    backend.send("</think>" + backend.wait_call(), "eos")
                    result = await asyncio.wait_for(run.ends.get(), 2)
                    self.assertEqual(len(run.harness.results), 1)
                    self.assertEqual(result, run.harness.results[-1])
                    self.assertEqual(result.reason, "stop")
                    self.assertIsNotNone(result.history)
                    self.assertTrue(run.harness.commands.empty())

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_TEST_CODEX"), "set SKYDIVELIGHT_TEST_CODEX for real CLI")
    async def test_real_cli_wait_before_eos_preserves_model_prefix(self):
        cli = CLI(executable=os.environ["SKYDIVELIGHT_TEST_CODEX"], timeout=15)
        for model in Model:
            with self.subTest(model=model):
                async with transport(model, timeout=32) as backend, asyncio.TaskGroup() as tasks:
                    run = Running(backend, None, None, cli=cli)
                    task = tasks.create_task(run.consume())
                    run.source.send(observe(10, words(0, "observe")))
                    backend.send("</think>" + backend.wait_call())
                    async with asyncio.timeout(15):
                        while run.harness.turn is None or not run.harness.state.commits:
                            await asyncio.sleep(.01)
                    self.assertFalse(run.harness.turn.closed)
                    backend.send("".join(backend.desktop("key('Left')")), "eos")
                    self.assertEqual((await run.command()).name, "key")
                    result = await run.ends.get()
                    self.assertEqual(result.reason, "stop")
                    self.assertIsNotNone(result.history)
                    self.assertEqual([m["tool_call_id"] for m in run.harness.tool_results],
                                     list(result.committed_calls))
                    self.assertEqual(len(result.committed_calls), 2)
                    run.source.send(observe(11))
                    backend.send("</think>" + backend.wait_call(), "eos")
                    second = await run.ends.get()
                    self.assertEqual(second.history.frame_seq, 11)
                    self.assertTrue(run.harness.commands.empty())
                    run.source.send(None)
                    await task
