"""Independent final parsing and exact, ordered continuations. CPU fixtures only."""

from dataclasses import replace
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from inference.api import HistoryUnavailable
from inference.models import Model, template_for
from inference.models.output import Output
from inference.models.reconcile import FinalReview
from . import test_public_session as live
from .fixtures import image
from .public_fixtures import reader, tokens, wire
from .test_output import batch


def paired(model):
    first, second = ("".join(wire(model, value=word)) for word in ("hello", "world"))
    if model is Model.DEEPSEEK:
        first = first.removesuffix("</｜DSML｜ calls>")
        second = second.removeprefix("<｜DSML｜ calls>")
    return first, second


class IndependentParse(unittest.TestCase):
    def test_private_example_never_opens_a_stream_or_uses_an_ordinal(self):
        for model in Model:
            for name, key, value in (("say", "text", "hidden"), ("js", "code", "type('abc')")):
                private = tokens("example " + "".join(wire(model, name, key, value)) + " secret")
                public = tokens("".join(wire(model, value="shown")))
                for batches in ([private], [[i] for i in private]):
                    parsed = []
                    def native(text):
                        parsed.append(text)
                        return "say", {"text": "shown"}
                    parser = Output(reader(model), {"say", "js"}, native,
                                    parse_all=lambda text: [native(text)])
                    for ids in batches:
                        self.assertFalse(parser.feed(batch(ids)))
                    self.assertFalse(parsed)
                    event, = parser.feed(batch([99, *public, 95], finish="stop"))
                    parser.reconcile("req", [event])
                    self.assertEqual((event.call_id, event.text), ("req/0", "shown"))
                    self.assertEqual(len(parsed), 2)
                    self.assertTrue(all("secret" not in text and "shown" in text for text in parsed))

    def test_missing_extra_reordered_changed_name_or_arguments(self):
        for model in Model:
            text = "".join(paired(model))
            original = [("say", {"text": "hello"}), ("say", {"text": "world"})]
            parser = Output(reader(model), {"say"}, lambda msg: original[int("world" in msg)])
            raw = batch([99, *tokens(text), 95], finish="stop")
            sent = parser.feed(raw)
            self.assertEqual(len(sent), 2)
            for changed in [original[::-1], original[:1], original + original,
                            [("type", original[0][1]), original[1]],
                            [original[0], ("say", {"text": "World"})]]:
                review = FinalReview(lambda actual: changed)
                review.accept(raw)
                with self.assertRaisesRegex(ValueError, "differ"):
                    review.verify("req", reader(model), sent)
            review = FinalReview(lambda actual: original)
            review.accept(raw)
            review.verify("req", reader(model), sent)
            for mutation in (dict(call_id="req/1"), dict(request_id="foreign"),
                             dict(frame_seq=999), dict(revision=1)):
                with self.assertRaises(ValueError):
                    review.verify("req", reader(model), [replace(sent[0], **mutation), sent[1]])

    def test_distinct_revisions_ignore_thought_and_only_keep_complete_invocations(self):
        for model in Model:
            first, second = paired(model)
            early = ("say", {"text": "hello"})
            seen = []

            def final(text):
                seen.append(text)
                return [early]

            parser = Output(reader(model), {"say"}, lambda _: early, parse_all=final)
            part = second[:second.index("world") + 3]
            issued = parser.feed(batch([*tokens("hidden"), 99, *tokens(first + part)], cut="say"))
            self.assertEqual([e.phase for e in issued], ["commit", "delta", "interrupted"])
            final_call = "".join(wire(model, value="hello"))
            later = parser.feed(batch([99, *tokens(final_call), 95], rev=1, finish="stop"))
            parser.reconcile("req", (issued[0], issued[2], later[0]))
            self.assertEqual(seen, [final_call, final_call])
            self.assertEqual(later[0].call_id, "req/2")

    def test_full_history_model_conventions_do_not_mutate_messages(self):
        for model in Model:
            tok = live.Codec(model)
            template = template_for(model, tok)
            args = '{"text":"ok"}'
            function = dict(name="say", arguments=args)
            history = [*live.MESSAGES, dict(role="assistant", content="", tool_calls=[
                dict(id="a", type="function", function=function)]),
                dict(role="tool", content="queued", tool_call_id="a"),
                dict(role="user", content=[dict(type="text", text="continue")])]
            with patch.object(tok, "apply_chat_template", wraps=tok.apply_chat_template) as render:
                template.initial(history, (image(1),), live.TOOLS)
                rendered = render.call_args.args[0][1]["tool_calls"][0]["function"]
                self.assertEqual(rendered["arguments"], json.loads(args) if model is Model.QWEN else args)
            self.assertEqual(function["arguments"], args)


class OrderedSession(unittest.IsolatedAsyncioTestCase):
    setUp = live.PublicSession.setUp
    setup_engine = live.PublicSession.setup_engine

    async def test_only_invalid_history_permits_rebuild(self):
        backend, engine = self.setup_engine(Model.QWEN)
        session = engine.session()
        seed = await session.prefill(live.MESSAGES, images=[image(1)])
        with self.assertRaises(HistoryUnavailable):
            async with session.resume(seed.history, "wrong kind"):
                self.fail()
        async with session.prepared(seed.history) as turn:
            backend.send("eos")
            done, = [event async for event in turn.events()]
        for owner, ref in ((session, seed.history), (engine.session(), done.history),
                           (session, "invalid")):
            with self.assertRaises(HistoryUnavailable):
                async with owner.resume(ref, "wrong reference"):
                    self.fail()
        for args in (dict(tool_results=[{}]), dict(text="<think>"), dict(image=image(1))):
            with self.assertRaises(ValueError) as caught:
                async with session.resume(done.history, **args):
                    self.fail()
            self.assertNotIsInstance(caught.exception, HistoryUnavailable)

    async def test_reconciliation_error_keeps_early_receipt_no_replay_or_stale_history(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            session = engine.session()
            async with session.turn(live.MESSAGES, images=[image(1)], tools=live.TOOLS) as turn:
                backend.send("eos")
                prior, = [e async for e in turn.events()]
            async with session.resume(prior.history, "new") as turn:
                backend.send("</think>" + "".join(wire(model, value="hello")))
                events = turn.events()
                early = await anext(events)
                self.assertEqual(early.phase, "commit")
                self.assertIsNone(turn.result)
                with patch.object(live.Parser, "extract_tool_calls", return_value=NS(
                    tools_called=True, tool_calls=[NS(function=NS(name="say", arguments='{"text":"oops"}'))]
                )):
                    backend.send("eos")
                    with self.assertRaisesRegex(ValueError, "differ"):
                        await anext(events)
                self.assertEqual(turn.result.reason, "error")
                self.assertIsNone(turn.result.history)
                self.assertEqual(turn.result.committed_calls, (early.call_id,))
                self.assertEqual([item async for item in events], [])
            with self.assertRaises(ValueError):
                async with session.resume(prior.history, "repeat"):
                    self.fail("consumed history must not be replayed")
            self.assertEqual(len(backend.inputs), 2)

    async def test_multiple_receipts_exact_sequence_and_pixels(self):
        def native(_parser, text, request):
            calls = [NS(function=NS(name="say", arguments=json.dumps({"text": word})))
                     for word in ("hello", "world") if word in text]
            return NS(tool_calls=calls, tools_called=True, content=None)

        for model in Model:
            backend, engine = self.setup_engine(model)
            session = engine.session()
            with patch.object(live.Parser, "extract_tool_calls", native):
                async with session.turn(live.MESSAGES, images=[image(1)], tools=live.TOOLS) as turn:
                    body = "</think>" + "".join(paired(model))
                    backend.send(body, "eos")
                    a, b, done = [item async for item in turn.events()]
            one = dict(role="tool", tool_call_id=a.call_id, content="queued A")
            two = dict(role="tool", tool_call_id=b.call_id, content="rejected B")
            for invalid in ([], [one], [one, one], [two, one], [one, two, two], None,
                            [one, dict(two, role="assistant")], [one, dict(two, content=2)],
                            [dict(one, content="<think>"), two]):
                with self.assertRaises(ValueError):
                    async with session.resume(done.history, "go", tool_results=invalid):
                        self.fail("bad receipts reached inference")
            self.assertEqual(len(backend.inputs), 1)
            async with session.resume(done.history, "go", image=image(2), tool_results=(one, two)) as turn:
                backend.send("eos")
                end, = [item async for item in turn.events()]
            self.assertEqual(end.history.frame_seq, 2)
            previous, current = [item.prompt for item in backend.inputs]
            eos = "<eos>" if model is Model.DEEPSEEK else "<|im_end|>"
            original = previous["prompt_token_ids"] + backend.ids(body + eos)
            self.assertEqual(original, current["prompt_token_ids"][:len(original)])
            self.assertEqual(current["multi_modal_uuids"]["image"][:1], previous["multi_modal_uuids"]["image"])
            suffix = backend.tokenizer.decode(current["prompt_token_ids"][len(original):], skip_special_tokens=False)
            self.assertLess(suffix.index("queued A"), suffix.index("rejected B"))
            self.assertLess(suffix.index("rejected B"), suffix.index("go"))
            self.assertNotIn("header", suffix)

    async def test_diagnostic_reader_cannot_resume_unchecked_tools(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            async with engine.session().turn(live.MESSAGES, images=[image(1)], tools=live.TOOLS) as turn:
                backend.send("</think>" + "".join(wire(model, value="hello")), "eos")
                self.assertTrue([item async for item in turn])
                self.assertEqual(turn.result.reason, "stop")
                self.assertIsNone(turn.result.history)
