"""Exercise real skydivelight scheduler decisions against a small in-memory upstream port."""

import unittest
from unittest.mock import patch

from inference.api import ObservationWindow

from inference.models import Model
from inference.vllm_backend.boundary import unpack
from inference.vllm_backend.engine import sample_from

from .public_fixtures import Bytes, tokens, wire
from .test_scheduler import FakeScheduler, Request, Status
from .fixtures import output


class Scheduler(FakeScheduler):
    max_model_len = 4096

    def _tokenizer(self):
        return Bytes()


def request(model, revision=0):
    item = Request(revision)
    item.max_tokens = item.sampling_params.max_tokens = 1200
    extra = item.sampling_params.extra_args
    extra.update(profile=model.value, begin=98, eos=95, end_user=94,
                 stream_names=["js", "say", "type"])
    if revision:
        item.prompt_token_ids = [99, 95, 80, 81, 82, 94, 98]
    return item


def start(model):
    scheduler = Scheduler()
    active = request(model)
    scheduler.add_request(active)
    return scheduler, active


class Cuts(unittest.TestCase):
    def test_qwen_discards_next_mtp_batch_before_issuing_any_new_tool(self):
        s, req = start(Model.QWEN)
        req.sampling_params.extra_args["qwen_tool_end"] = 96
        req.num_output_placeholders = 4
        req.num_computed_tokens = 5
        s.add_request(request(Model.QWEN, 1))
        self.assertEqual(s._update_request_with_output(req, [99, 97, 51, 96]), ([], True))
        self.assertEqual((req.num_output_placeholders, req.num_computed_tokens), (0, 1))
        self.assertEqual(req.output_token_ids, [])
        self.assertEqual(req.skydivelight.remaining, 1200)

    def test_qwen_say_sampled_close_at_deadline_is_not_an_interruption(self):
        for now in (122, 123, 124):
            s, req = start(Model.QWEN)
            req.sampling_params.extra_args.update(opens=[97], qwen_tool_end=96)
            head, tail = wire(Model.QWEN, "say", "text", "已完成")
            opening = [99, *tokens(head + tail.removesuffix("</tool_call>"))]
            self.assertFalse(s._update_request_with_output(req, opening)[1])
            req.num_output_placeholders = 0
            req.num_computed_tokens = req.num_tokens
            pending = request(Model.QWEN, 1)
            pending.sampling_params.extra_args["deadline_ns"] = 123
            s.add_request(pending)
            with patch("inference.vllm_backend.scheduler.monotonic_ns", return_value=now):
                self.assertEqual(s._update_request_with_output(req, [96, 97, 22]), ([96], True))
            self.assertEqual(req.skydivelight.edit.kind, "public")
            self.assertEqual(req.output_token_ids, [*opening, 96])

    def test_qwen_takes_through_first_tool_close_only(self):
        s, req = start(Model.QWEN)
        req.sampling_params.extra_args.update(opens=[97], qwen_tool_end=96)
        head, _ = wire(Model.QWEN, "click", "x", "10")
        self.assertFalse(s._update_request_with_output(req, [99, *tokens(head)])[1])
        req.num_output_placeholders = 6
        req.num_computed_tokens = req.num_tokens + 5
        s.add_request(request(Model.QWEN, 1))
        self.assertEqual(s._update_request_with_output(req, [21, 96, 97, 22]), ([21, 96], True))
        self.assertEqual(req.num_output_placeholders, 4)  # The fake upstream does not consume its two.
        self.assertEqual(req.output_token_ids[-2:], [21, 96])

    def test_partial_input_uses_exact_repair_offsets_and_remaining_budget(self):
        for model in Model:
            for name, field, value in (("js", "code", "type('字"),
                                       ("say", "text", "only a prefix")):
                s, req = start(model)
                partial, _ = wire(model, name, field, value)
                accepted = [42, 99, *tokens(partial)]
                before, last = accepted[:-1], accepted[-1:]
                self.assertFalse(s._update_request_with_output(req, before)[1])
                s.add_request(request(model, 1))
                self.assertTrue(s._update_request_with_output(req, last)[1])
                update = req.streaming_queue.popleft()
                base = req.num_tokens
                self.assertTrue(s._update_request_as_session(req, update))
                rev, edit = unpack(req.stop_reason)
                self.assertEqual(rev, 1)
                self.assertEqual(edit.kind, "type" if name == "js" else "say")
                self.assertIn("interrupted", Bytes().decode(edit.notice))
                self.assertEqual(req.prompt_token_ids[2:base], accepted)
                self.assertEqual(req.prompt_token_ids[base:], list(edit.apply(update.prompt_token_ids)))
                self.assertEqual(req.mm_features[0].mm_position.offset, base + 2 + edit.shift)
                self.assertEqual(req.max_tokens, 1200 - len(accepted))
                self.assertEqual(req.sampling_params.thinking_token_budget, 7)
                self.assertEqual(sample_from(output(last, "stop", req.stop_reason)).edit, edit)
                req.status = Status.RUNNING
                s.add_request(request(model, 2))
                self.assertTrue(s._update_request_with_output(req, [55])[1])
                self.assertTrue(s._update_request_as_session(req, req.streaming_queue.popleft()))
                self.assertEqual(unpack(req.stop_reason)[1].kind, "thinking")

    def test_period_is_based_on_previous_image_not_on_render_end(self):
        for hz in (1, 2, 2.5):
            period = round(1e9 / hz)
            for changed, speech in ((True, False), (False, True), (False, False)):
                window = ObservationWindow.since(17, hz=hz, changed=changed, speech_pending=speech)
                self.assertEqual(window.deadline_ns, 17 + 2 * period)
                self.assertEqual(window.due_ns, 17 + period * (1 if changed or speech else 2))
        for hz in (False, 0, -1, 1e-18, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ObservationWindow.since(17, hz=hz, changed=False)

    def test_ordinary_commands_wait_until_deadline_then_drop_without_repair(self):
        for model in Model:
            for value in ("move(100,2", "drag(20,30,40,2", "click(1"):
                s, req = start(model)
                head, _ = wire(model, "js", "code", value)
                pending = request(model, 1)
                pending.sampling_params.extra_args["deadline_ns"] = 123
                s.add_request(pending)
                with patch("inference.vllm_backend.scheduler.monotonic_ns", side_effect=[122, 123]):
                    self.assertFalse(s._update_request_with_output(req, [99, *tokens(head)])[1])
                    self.assertTrue(s._update_request_with_output(req, tokens("0"))[1])
                self.assertTrue(s._update_request_as_session(req, req.streaming_queue.popleft()))
                rev, edit = unpack(req.stop_reason)
                self.assertEqual((rev, edit.kind, edit.closure), (1, "discarded", ()))
                self.assertIn("without submission", Bytes().decode(edit.notice))
                self.assertEqual(req.prompt_token_ids[-2:], [94, 98])

    def test_expired_disabled_stream_is_dropped_too(self):
        for model in Model:
            for name, field, value in (("js", "code", "type('abc"), ("say", "text", "abc")):
                s, req = start(model)
                req.sampling_params.extra_args["stream_names"] = []
                head, _ = wire(model, name, field, value)
                pending = request(model, 1)
                pending.sampling_params.extra_args["deadline_ns"] = 1
                s.add_request(pending)
                self.assertTrue(s._update_request_with_output(req, [99, *tokens(head)])[1])
                edit = req.skydivelight.edit
                self.assertEqual((edit.kind, edit.closure), ("discarded", ()))

    def test_action_notice_keeps_closed_prefix_and_never_fills_unfinished_group(self):
        for model in Model:
            s, req = start(model)
            req.sampling_params.extra_args.update(stream_names=["js"], stream_kinds=["action"])
            head, _ = wire(model, "js", "code", "click(10,20);group(() => {key('x');")
            pending = request(model, 1)
            pending.sampling_params.extra_args["deadline_ns"] = 1
            s.add_request(pending)
            self.assertTrue(s._update_request_with_output(req, [99, *tokens(head)])[1])
            edit = req.skydivelight.edit
            self.assertEqual((edit.kind, edit.closure), ("discarded", ()))
            self.assertIn("Closed actions in the same call", Bytes().decode(edit.notice))

    def test_compound_cut_requires_both_the_tool_and_the_literal_kind(self):
        for model in Model:
            for kind, other in (("type", "say"), ("say", "type")):
                for allowed in (kind, other):
                    with self.subTest(model=model, kind=kind, allowed=allowed):
                        s, req = start(model)
                        req.sampling_params.extra_args.update(stream_names=["js"], stream_kinds=[allowed])
                        head, _ = wire(model, "js", "code", f"{kind}('hel")
                        pending = request(model, 1)
                        pending.sampling_params.extra_args["deadline_ns"] = 123
                        s.add_request(pending)
                        with patch("inference.vllm_backend.scheduler.monotonic_ns", side_effect=[122, 123]):
                            early = s._update_request_with_output(req, [99, *tokens(head)])[1]
                            self.assertEqual(early, kind == allowed == "type")
                            if not early:
                                self.assertTrue(s._update_request_with_output(req, tokens("l"))[1])
                        edit = req.skydivelight.edit
                        self.assertEqual(edit.kind, kind if kind == allowed else "discarded")
                        self.assertEqual(bool(edit.closure), kind == allowed)

    def test_stream_cut_only_finishes_unsampled_markup(self):
        for model in Model:
            for name, field, text in (("js", "code", "type('abc')"),
                                      ("type", "text", "abc"), ("say", "text", "abc")):
                s, req = start(model)
                head, tail = wire(model, name, field, text)
                pending = request(model, 1)
                pending.sampling_params.extra_args["deadline_ns"] = 1
                s.add_request(pending)
                self.assertTrue(s._update_request_with_output(req, [99, *tokens(head + tail[:5])])[1])
                edit = req.skydivelight.edit
                self.assertEqual(edit.kind, "say" if name == "say" else "type")
                self.assertEqual(Bytes().decode(edit.closure), tail[5:])
                self.assertIn("interrupted", Bytes().decode(edit.notice))

    def test_safe_typing_may_cut_early_but_timed_caption_waits(self):
        for model in Model:
            for name, key, literal in (("js", "code", "type('part"),
                                       ("say", "text", "caption")):
                s, req = start(model)
                head, _ = wire(model, name, key, literal)
                pending = request(model, 1)
                pending.sampling_params.extra_args["deadline_ns"] = 123
                s.add_request(pending)
                with patch("inference.vllm_backend.scheduler.monotonic_ns", side_effect=[122, 123]):
                    early = s._update_request_with_output(req, [99, *tokens(head)])[1]
                    self.assertEqual(early, name == "js")
                    if not early:
                        self.assertTrue(s._update_request_with_output(req, tokens("!"))[1])
                self.assertEqual(req.skydivelight.edit.kind, "type" if early else "say")

    def test_wait_for_complete_click_never_guess_partial_coordinate(self):
        for model in Model:
            s, req = start(model)
            head, tail = wire(model, "click", "x", "12")
            s.add_request(request(model, 1))
            self.assertFalse(s._update_request_with_output(req, [99, *tokens(head)])[1])
            self.assertTrue(s._update_request_with_output(req, tokens("3" + tail))[1])
            self.assertTrue(s._update_request_as_session(req, req.streaming_queue.popleft()))
            self.assertEqual(unpack(req.stop_reason)[1].kind, "public")

    def test_public_cut_waits_for_utf8_and_can_be_declined_for_capacity(self):
        for model in Model:
            s, req = start(model)
            s.add_request(request(model, 1))
            ids = tokens("图")
            self.assertFalse(s._update_request_with_output(req, [99, *ids[:-1]])[1])
            self.assertTrue(s._update_request_with_output(req, ids[-1:])[1])

            s, req = start(model)
            s.max_model_len = 12
            s.num_sampled_tokens_per_step = 6
            s.add_request(request(model, 1))
            self.assertFalse(s._update_request_with_output(req, [42])[1])

    def test_reject_corrupted_boundary_metadata(self):
        for value in ("0", "01", "-3", "2|not-json", '2|["type",[],[],0]', '2|["discarded",[1],[2],1]', "x"):
            with self.assertRaises(RuntimeError):
                unpack("skydivelight:continue:" + value)

    def test_explicit_reasoning_end_does_not_cut_a_click_in_half(self):
        s, req = start(Model.QWEN)
        req.sampling_params.extra_args["opens"] = [97]
        head, tail = wire(Model.QWEN, "click", "x", "10")
        s.add_request(request(Model.QWEN, 1))
        self.assertFalse(s._update_request_with_output(req, [99, *tokens(head)])[1])
        self.assertTrue(s._update_request_with_output(req, tokens(tail))[1])
        self.assertEqual(req.skydivelight.edit.kind, "public")

    def test_tool_marker_inside_thought_is_not_a_public_action(self):
        s, req = start(Model.QWEN)
        req.sampling_params.extra_args["opens"] = [97]
        head, _ = wire(Model.QWEN, "click", "x", "10")
        s.add_request(request(Model.QWEN, 1))
        self.assertTrue(s._update_request_with_output(req, tokens(head))[1])
        self.assertTrue(req.skydivelight.thinking)
        self.assertEqual(req.skydivelight.edit.kind, "thinking")
