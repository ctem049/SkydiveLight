"""Public events must be justified by accepted tokens, not markup-shaped text."""

import json
import unittest

from inference.api import Content, Delta, StreamPolicy, ToolFragment
from inference.models import Model
from inference.models.output import Output

from .public_fixtures import Bytes, reader, tokens, wire


def batch(ids, *, rev=0, cut=None, finish=None):
    return Delta("req", rev, 10 + rev, tuple(ids), 0, finish, cut)


class OutputTests(unittest.TestCase):
    def test_many_nonstreaming_tools_do_not_exhaust_the_explicit_allowlist(self):
        source = reader(Model.QWEN, streams=StreamPolicy(("say",)))
        names = {"say"} | {f"tool{i}" for i in range(64)}
        parser = Output(source, names, None)
        head, _ = wire(Model.QWEN, value="hello")
        delta, = parser.feed(batch([99, *tokens(head)]))
        self.assertEqual((delta.phase, delta.text), ("delta", "hello"))

    def test_disabled_kind_in_compound_tool_has_one_full_call_and_no_prefix(self):
        for model in Model:
            for kind, allowed in (("type", "say"), ("say", "type")):
                with self.subTest(model=model, kind=kind):
                    native = "js", {"code": f"{kind}('hello')"}
                    source = reader(model, streams=StreamPolicy(("js",), (allowed,)))
                    parser = Output(source, {"js"}, lambda _: native, parse_all=lambda _: [native])
                    head, tail = wire(model, "js", "code", f"{kind}('hel")
                    self.assertEqual(parser.feed(batch([99, *tokens(head)])), ())
                    end, = parser.feed(batch(tokens("lo')" + tail), finish="stop"))
                    self.assertEqual((end.phase, end.stream, end.text, end.offset), ("commit", None, "", 0))
                    self.assertEqual(json.loads(end.arguments_json), native[1])
                    parser.reconcile("req", (end,))

    def test_both_models_keep_the_complete_program_under_the_original_ticket(self):
        for model in Model:
            for name, field, start, suffix in (
                ("js", "code", "type('hel", "lo');key('Enter')"),
            ):
                with self.subTest(model=model, tool=name):
                    native = name, {field: start + suffix}
                    parser = Output(reader(model), {name}, lambda _: native, parse_all=lambda _: [native])
                    head, end = wire(model, name, field, start)
                    first, = parser.feed(batch([99, *tokens(head)]))
                    self.assertEqual((first.phase, first.text), ("delta", "hel"))
                    final, = parser.feed(batch(tokens(suffix + end), finish="stop"))
                    self.assertEqual((final.phase, final.call_id, final.offset), ("commit", first.call_id, 3))
                    self.assertEqual(json.loads(final.arguments_json), native[1])
                    parser.reconcile("req", (final,))

    def test_stream_cut_never_synthesizes_a_following_tool(self):
        for model in Model:
            for name, field, start, missing in (
                ("js", "code", "type('hel", "')"),
                ("js", "code", "say('hel", "')"),
            ):
                with self.subTest(model=model, tool=name, prefix=start):
                    head, end = wire(model, name, field, start)
                    blocked = reader(model, streams=StreamPolicy(()))
                    parser = reader(model, streams=StreamPolicy((name,)))
                    for source in (blocked, parser):
                        self.assertFalse(list(source.read([99, *tokens(head)])))
                    self.assertIsNone(blocked.cut())
                    kind = "say" if start.startswith("say") else "type"
                    self.assertEqual(parser.cut(), (kind, missing + end.lstrip("\n")))
                    # A sampled literal terminator must not be added twice.
                    self.assertFalse(list(parser.read(tokens(missing + end[:5]))))
                    self.assertEqual(parser.cut(), (kind, end[5:]))

    def test_literal_currency_and_code_in_both_streams(self):
        for model in Model:
            for name in ("say", "type"):
                final = "报价 $20，`echo $HOME` and 2 < 3 = true！"
                parser = Output(reader(model), {name}, lambda _: (name, {"text": final}))
                body, close = wire(model, name, "text", final)
                parts = []
                for chunk in (body[:-9], body[-9:], close):
                    inputs = tokens(chunk) if parts else [99, *tokens(chunk)]
                    parts.extend(parser.feed(batch(inputs)))
                self.assertEqual(parts[-1].phase, "commit")
                self.assertEqual("".join(p.text for p in parts), final)
                self.assertGreater(len(parts), 1)

    def test_say_literal_comparison_does_not_cancel_a_verified_reply(self):
        for model in Model:
            full = "检查 a<b 这行"
            native = ("say", {"text": full})
            parser = Output(reader(model), {"say"}, lambda _: native, parse_all=lambda _: [native])
            head, end = wire(model, value=full)
            first, = parser.feed(batch([99, *tokens(head[:-5])]))
            self.assertEqual(first.phase, "delta")
            self.assertEqual(parser.feed(batch(tokens(head[-5:]))), ())
            final, = parser.feed(batch(tokens(end), finish="stop"))
            self.assertEqual((final.phase, final.offset), ("commit", len(first.text)))
            self.assertEqual(json.loads(final.arguments_json), {"text": full})
            parser.reconcile("req", (final,))

    def test_say_defers_trailing_whitespace_until_it_is_stable(self):
        for model in Model:
            for final in ("看这里", "看这里 \t"):
                parser = Output(reader(model), {"say"}, lambda _: ("say", {"text": final}))
                head, end = wire(model, value="看这里 \t")
                preview, = parser.feed(batch([99, *tokens(head)]))
                self.assertEqual(preview.text, "看这里")
                done, = parser.feed(batch(tokens(end)))
                self.assertEqual((done.phase, done.offset), ("commit", 3))
                self.assertEqual(preview.text + done.text, final)
            parser = Output(reader(model), {"say"}, None)
            first, = parser.feed(batch([99, *tokens(head)]))
            more, = parser.feed(batch(tokens("Now  ")))
            self.assertEqual((more.offset, more.text), (3, " \tNow"))
            self.assertEqual(parser.feed(batch(tokens("  "))), ())
            interrupted, = parser.feed(batch([], cut="say"))
            self.assertEqual((interrupted.phase, interrupted.offset), ("interrupted", 8))
            typed, _ = wire(model, name="type", value="a ")
            text, = Output(reader(model), {"type"}, None).feed(batch([99, *tokens(typed)]))
            self.assertEqual(text.text, "a ")

    def test_deadline_does_not_reissue_completed_tool_or_commit_fragment(self):
        for model in Model:
            parser = Output(reader(model), {"click"}, lambda _: ("click", {"x": 1}))
            complete = "".join(wire(model, "click", "x", "1"))
            fragment, _ = wire(model, "click", "x", "12")
            issued, = parser.feed(batch([99, *tokens(complete + fragment)], cut="discarded"))
            self.assertEqual((issued.phase, issued.call_id, issued.frame_seq), ("commit", "req/0", 10))
            later, = parser.feed(batch([99, *tokens("Done")], rev=1, finish="stop"))
            self.assertEqual((later.text, later.frame_seq), ("Done", 11))

    def test_no_thought_and_no_split_unicode_or_delimiter(self):
        for model in Model:
            parser = Output(reader(model), {"say"}, lambda text: ("say", {"text": "北京🪶"}))
            start, end = wire(model, value="北京🪶")
            ids = tokens("private") + [99] + tokens("公开" + start + end)
            events = [event for i in ids for event in parser.feed(batch([i]))]
            self.assertEqual("".join(e.text for e in events if isinstance(e, Content)), "公开")
            parts = [e for e in events if isinstance(e, ToolFragment)]
            self.assertEqual("".join(e.text for e in parts), "北京🪶")
            self.assertEqual(parts[-1].phase, "commit")
            self.assertEqual(parts[-1].offset, 3)
            self.assertEqual({e.call_id for e in parts}, {"req/0"})
            self.assertEqual(json.loads(parts[-1].arguments_json), {"text": "北京🪶"})

    def test_qwen_markup_without_control_token_is_display_only(self):
        parser = Output(reader(Model.QWEN), {"say"}, None)
        example = "".join(wire(Model.QWEN))
        events = parser.feed(batch([99, *Bytes().encode(example)]))
        self.assertEqual(events, (Content("req", 0, 10, example),))

    def test_first_tool_ready_before_eos_and_second_independent(self):
        for model in Model:
            a = "".join(wire(model, "click", "x", "1"))
            b = "".join(wire(model, "click", "x", "2"))
            if model is Model.DEEPSEEK:
                a = a.removesuffix("</｜DSML｜ calls>")
                b = b.removeprefix("<｜DSML｜ calls>")
            calls = iter([1, 2])
            parse = lambda body: ("click", {"x": next(calls)})
            parser = Output(reader(model), {"click"}, parse)
            first, = parser.feed(batch([99, *tokens(a)]))
            second, = parser.feed(batch(tokens(b)))
            self.assertEqual((first.call_id, second.call_id), ("req/0", "req/1"))
            self.assertEqual(parser.feed(batch([95], finish="stop")), ())
            parser = Output(reader(model), {"click"}, lambda _: ("click", {"x": 3}))
            together = parser.feed(batch([99, *tokens(a + b)]))
            self.assertEqual([e.call_id for e in together], ["req/0", "req/1"])

    def test_typed_literal_and_commit_suffix_never_repeat(self):
        for model in Model:
            command = "type('ab"
            head, tail = wire(model, "js", "code", command)
            actual = command + "cd')"
            parser = Output(reader(model), {"js"},
                            lambda _: ("js", {"code": actual}))
            a, = parser.feed(batch([99, *tokens(head)]))
            b, = parser.feed(batch(tokens("cd')" + tail)))
            self.assertEqual((a.stream, a.delay_ms, a.text), ("type", None, "ab"))
            self.assertEqual((b.offset, b.text, b.phase), (2, "cd", "commit"))
            self.assertEqual(a.call_id, b.call_id)

    def test_prefix_rejects_changed_typed_text(self):
        for model in Model:
            head, tail = wire(model, "js", "code", "type('ab")
            parser = Output(reader(model), {"js"}, lambda _: ("js", {"code": "type('zbcd')"}))
            first, = parser.feed(batch([99, *tokens(head)]))
            self.assertEqual((first.text, first.clear_modifiers, first.delay_ms), ("ab", False, None))
            with self.assertRaisesRegex(ValueError, "prefix changed"):
                parser.feed(batch(tokens("cd')" + tail)))

    def test_cut_does_not_inject_closure_or_duplicate_name(self):
        for model in Model:
            for name in ("say", "type"):
                head, _ = wire(model, name=name, value="abc")
                parser = Output(reader(model), {name}, None)
                prefix, stopped = parser.feed(batch([99, *tokens(head)], cut=name))
                self.assertEqual(prefix.text, "abc")
                self.assertEqual((stopped.phase, stopped.offset, stopped.text),
                                 ("interrupted", 3, ""))
                self.assertIsNone(stopped.arguments_json)
                item, = parser.feed(batch([99, *tokens("ok")], rev=1))
                self.assertEqual((item.revision, item.frame_seq), (1, 11))

    def test_reject_undeclared_native_mismatch_and_duplicate(self):
        for model in Model:
            body = "".join(wire(model))
            for allowed, native in ((set(), None), ({"say"}, lambda _: ("type", {"text":"hi"}))):
                with self.assertRaises(ValueError):
                    Output(reader(model), allowed, native).feed(batch([99, *tokens(body)]))
        text = "<tool_call><function=say>" + "<parameter=text>hi</parameter>" * 2
        with self.assertRaises(ValueError):
            Output(reader(Model.QWEN), {"say"}, None).feed(
                batch([99, *tokens(text + "</function></tool_call>")])
            )

    def test_unsafe_prefix_and_partial_normal_call_never_dispatch(self):
        for model in Model:
            for command in ("echo('ab", "move(1,", "key('ab' extra", "type({interval:111},'a"):
                head, _ = wire(model, "js", "code", command)
                parser = Output(reader(model), {"js"}, None)
                self.assertFalse(parser.feed(batch([99, *tokens(head)], finish="length")))
            head, _ = wire(model, "click", "x", "12")
            parser = Output(reader(model), {"click"}, None)
            self.assertFalse(parser.feed(batch([99, *tokens(head)], finish="stop")))
