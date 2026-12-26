"""Synthetic chat templates and engine transport, never import the desktop or an old engine."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import patch

from inference.api import SessionOptions
from inference.service import LocalEngine
from inference.api import RGB
from inference.models import Model, template_for
from inference.models.base import Prompt
from inference.vllm_backend.engine import VLLM, engine_options
from inference.vllm_backend.multimodal import _payload, render as render_prompt


async def smoke(engine):
    """Probe a cut in one logical generation. Does not score the answer."""
    session = LocalEngine(engine, rank=0, defaults=SessionOptions(max_tokens=512)).session(SessionOptions())
    initial = RGB(1, 512, 384, bytes([200, 50, 10]) * (512 * 384))
    second = RGB(2, 512, 256, bytes([20, 80, 210]) * (512 * 256))
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {
            "type": "text",
            "text": "Compute 1397 times 1859 and name the dominant color of the newest image."
        }],
    }]
    receipt = appended = finish = None
    counts = [0, 0]
    async with session.turn(messages, images=[initial]) as turn:
        async for delta in turn:
            if delta.frame_seq != delta.revision + 1 or delta.request_id != turn.id:
                raise RuntimeError("wrong observation scope")
            counts[delta.revision] += len(delta.token_ids)
            if delta.token_ids and appended is None:
                appended = True
                if not delta.finish:
                    try:
                        receipt = turn.append("Use the new image instead.", image=second)
                    except RuntimeError:
                        if not turn.closed:
                            raise
            finish = delta.finish

    return dict(outcome=receipt.status, tokens_by_revision=counts, finish=finish, request_id=turn.id)


class Tokenizer:
    def __init__(self, model):
        self.model = model
        markers = (
            "<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|image_pad|>",
            "<｜User｜>", "<｜Assistant｜>", "<｜deepseek_image｜>", "<eos>", "<tool_call>"
        )
        self.vocab = {k: i for i, k in enumerate(markers, 1)}
        self.eos_token_id = self.vocab["<eos>"]
        self.all_special_ids = list(self.vocab.values())

    def get_vocab(self):
        return self.vocab

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = []
        while text:
            token = next((t for t in self.vocab if text.startswith(t)), text[0])
            ids.append(self.vocab.get(token, 1000 + ord(token[0])))
            text = text[len(token):]
        return ids

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["reasoning_effort"] == "low" and kwargs["add_generation_prompt"]
        ds = self.model == Model.DEEPSEEK
        content = ""
        for part in messages[-1]["content"]:
            if part["type"] == "text":
                content += part["text"]
            elif ds:
                assert part["type"] == "image_url"
                order = kwargs["image_order"]
                order.append(len(order))
                content += "<｜deepseek_image｜>"
            else:
                assert part["type"] == "image"
                content += "<|image_pad|>"
        if ds:
            assert not kwargs["drop_thinking"]
            return "header<｜User｜>" + content + "<｜Assistant｜><think>"
        assert kwargs["preserve_thinking"]
        return ("<|im_start|>system\nheader<|im_end|>\n<|im_start|>user\n"
                + content + "<|im_end|>\n<|im_start|>assistant\n<think>")


class ProfileTests(TestCase):
    def test_image_count_defaults_and_explicit_tuning(self):
        for model in Model:
            defaults = engine_options(model, Path.cwd())
            self.assertEqual(defaults["limit_mm_per_prompt"], {"image": sys.maxsize})
            for image in (0, 42, {"count": 100, "width": 640}):
                tuning = {"limit_mm_per_prompt": {"image": image, "video": 0}}
                opts = engine_options(model, Path.cwd(), tuning=tuning)
                self.assertEqual(opts["limit_mm_per_prompt"], {"image": image, "video": 0})
            for image in ({"width": 640}, {"width": 640, "count": None}):
                tuning = {"limit_mm_per_prompt": {"image": dict(image), "audio": 2}}
                opts = engine_options(model, Path.cwd(), tuning=tuning)
                self.assertEqual(opts["limit_mm_per_prompt"],
                                 {"image": {"width": 640, "count": sys.maxsize}, "audio": 2})
                self.assertEqual(tuning["limit_mm_per_prompt"]["image"], image)

    def test_model_options(self):
        for model, method, n in ((Model.QWEN, "mtp", 3), (Model.DEEPSEEK, "dspark", 5)):
            args = engine_options(model, Path.cwd(), speculative=method)
            self.assertEqual(args["speculative_config"]["num_speculative_tokens"], n)
            self.assertEqual(args["served_model_name"], [model.value])
            self.assertTrue(args["enable_prefix_caching"] and args["async_scheduling"])
            self.assertNotIn("speculative_config", engine_options(model, Path.cwd()))
        with self.assertRaises(ValueError):
            engine_options(Model.DEEPSEEK, Path.cwd(), speculative="mtp")
        with self.assertRaises(ValueError):
            engine_options(Model.QWEN, Path.cwd(), tp=0)

    def test_tuning_does_not_mutate_model_defaults_or_scheduler(self):
        opts = engine_options(Model.QWEN, Path.cwd(), speculative="mtp", draft_tokens=2,
                              tuning={"max_num_seqs": 9})
        self.assertEqual(opts["speculative_config"]["num_speculative_tokens"], 2)
        self.assertEqual(opts["max_num_seqs"], 9)
        base = engine_options(Model.QWEN, Path.cwd(), speculative="mtp")
        self.assertEqual(base["speculative_config"]["num_speculative_tokens"], 3)
        with self.assertRaises(ValueError):
            engine_options(Model.QWEN, Path.cwd(), tuning={"scheduler_cls": "changed"})
        with self.assertRaises(ValueError):
            engine_options(Model.QWEN, Path.cwd(), draft_tokens=9)

    def test_model_update_has_single_frame_and_no_duplicate_history(self):
        for model in Model:
            template = template_for(model, Tokenizer(model))
            frame = RGB(1, 256, 256, bytes(256 * 256 * 3))
            p = template.update("继续 / continue", frame)
            self.assertEqual(p.ids[:2], (template.end, template.eos))
            self.assertEqual(p.ids[-1], template.begin)
            self.assertEqual(p.ids.count(template.pad), 1)
            self.assertEqual(p.images, (frame,))
            self.assertNotIn(1000 + ord("h"), p.ids)
            self.assertFalse(template.update("text", None).images)
            with self.assertRaises(ValueError):
                template.update("</think>", frame)
            with self.assertRaises(ValueError):
                template.initial([{"role": "user", "content": []}], [frame])

    def test_invalid_images_and_cache_scope(self):
        pixels = bytes(512 * 256 * 3)
        a, b = RGB(1, 512, 256, pixels), RGB(2, 256, 512, pixels)
        self.assertNotEqual(a.cache_key("X"), b.cache_key("X"))
        self.assertNotEqual(a.cache_key("X"), a.cache_key("Y"))
        self.assertEqual(a.cache_key("X"), RGB(3, 512, 256, pixels).cache_key("X"))
        cases = [(123, 256, pixels), (512, 256, b""), (512, 256, bytearray(pixels))]
        for width, height, data in cases:
            with self.assertRaises(ValueError):
                RGB(1, width, height, data)

    def test_template_effort_is_fixed_per_backend(self):
        for model in Model:
            t = Tokenizer(model)
            t.apply_chat_template = lambda *args, **kwargs: kwargs["reasoning_effort"]
            highest, wrong = ("max", "xhigh") if model is Model.DEEPSEEK else ("xhigh", "max")
            for choice, expected in ((None, "low"), ("high", "high"), (highest, highest)):
                profile = template_for(model, t, reasoning_effort=choice)
                self.assertEqual(profile.render([], 0, None), expected)
            with self.assertRaises(ValueError):
                template_for(model, t, reasoning_effort="off")
            with self.assertRaises(ValueError):
                template_for(model, t, reasoning_effort=wrong)

    def test_payload_without_images(self):
        p = template_for(Model.QWEN, Tokenizer(Model.QWEN)).update("one", None)
        expected = dict(cache_salt="scope", prompt_token_ids=list(p.ids))
        self.assertEqual(_payload(p, "scope"), expected)


class Transport:
    def __init__(self, model):
        self.model = model
        self.input_processor = NS(renderer=self, model_config=None)
        self.closed = False
        self.inputs = []
        self.skip = []

    def get_tokenizer(self):
        return Tokenizer(self.model)

    async def render_cmpl_async(self, prompts, *, skip_mm_cache):
        raw, = prompts
        images = raw["multi_modal_data"]["image"]
        self.skip.append(skip_mm_cache)
        hashes = ["uuid:" + k for k in raw["multi_modal_uuids"]["image"]]
        return [dict(raw, mm_placeholders={"image": list(range(len(images)))}, mm_kwargs={"image": images},
                     mm_hashes={"image": hashes})]

    async def generate(self, inputs, params, request_id, *, data_parallel_rank):
        def out(ids, finish=None, marker=None):
            part = NS(token_ids=ids, finish_reason=finish, stop_reason=marker)
            return NS(request_id=request_id, outputs=[part])

        assert data_parallel_rank == 0
        try:
            self.inputs.append(await anext(inputs))
            yield out([21])
            self.inputs.append(await anext(inputs))
            yield out([22, 23], "stop", "skydivelight:continue:1")
            yield out([24], "stop")
        finally:
            await inputs.aclose()
            self.closed = True


class BindingTests(IsolatedAsyncioTestCase):
    async def test_resume_past_999_cached_images(self):
        first = RGB(1, 256, 256, bytes(256 * 256 * 3))
        first.cache_key("scope")
        prefix = tuple(first.resequence(seq) for seq in range(1, 1000))
        last = RGB(1000, 256, 256, b"abc" * 65536)
        for model in Model:
            engine = Transport(model)
            engine.mm_processor_cache = NS(is_cached_item=lambda key: True)
            limit = engine_options(model, Path.cwd())["limit_mm_per_prompt"]["image"]

            def parse(cfg, raw):
                images = raw["multi_modal_data"]["image"]
                self.assertLessEqual(len(images), limit)
                self.assertEqual(images, [None] * 999 + [(256, 256)])
                return raw

            stats = {}
            pad = template_for(model, engine.get_tokenizer()).pad
            prompt = Prompt((pad,) * 1000, prefix + (last,), len(prefix))
            with patch.dict(sys.modules, {
                "vllm.renderers.inputs.preprocess": NS(parse_model_prompt=parse),
                "PIL": NS(Image=NS(frombytes=lambda mode, size, data: size)),
            }):
                await render_prompt(engine, prompt, 0, "scope", stats=stats)
            self.assertEqual((stats["images"], stats["reused"], stats["new"]), (1000, 999, 1))

    async def test_full_smoke_with_in_memory_transport(self):
        bindings = {
            "vllm": NS(SamplingParams=NS),
            "vllm.engine.protocol": NS(StreamingInput=NS),
            "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta")),
            "vllm.renderers.inputs.preprocess": NS(parse_model_prompt=lambda cfg, raw: raw),
            "PIL": NS(Image=NS(frombytes=lambda mode, size, data: size)),
        }
        for model in Model:
            transport = Transport(model)
            with patch.dict(sys.modules, bindings):
                # This single-use transport checks the independent request ID.
                result = await smoke(VLLM(model, transport, 1, continuous_idle_s=0))
            self.assertEqual(result["outcome"], "applied")
            self.assertEqual(result["tokens_by_revision"], [3, 1])
            self.assertEqual(result["finish"], "stop")
            self.assertTrue(transport.closed)
            self.assertEqual(transport.skip, [False, True])
            first, next_input = transport.inputs
            self.assertEqual(first.prompt["cache_salt"], next_input.prompt["cache_salt"])
            self.assertNotEqual(
                first.prompt["multi_modal_uuids"], next_input.prompt["multi_modal_uuids"]
            )
            self.assertEqual(first.sampling_params.extra_args["revision"], 0)
            self.assertEqual(next_input.sampling_params.extra_args["revision"], 1)
            extra = next_input.sampling_params.extra_args
            self.assertEqual(extra["skydivelight_id"], result["request_id"])
            self.assertEqual(extra["append_reserve_tokens"], 256 if model is Model.DEEPSEEK else 0)
            self.assertEqual(next_input.sampling_params.thinking_token_budget, 128)
            for request in transport.inputs:
                sp = request.sampling_params
                self.assertEqual((sp.temperature, sp.seed, sp.top_p, sp.top_k), (1, 42, 0.95, 20))
            self.assertFalse(first.sampling_params.detokenize)

    async def test_deepseek_append_reserve_override(self):
        for value in (0, 65):
            backend = VLLM(Model.DEEPSEEK, Transport(Model.DEEPSEEK), 1,
                           append_reserve_tokens=value)
            self.assertEqual(backend.append_reserve, value)
        for model, value in ((Model.QWEN, 256), (Model.DEEPSEEK, -1), (Model.DEEPSEEK, True)):
            with self.assertRaises(ValueError):
                VLLM(model, Transport(model), 1, append_reserve_tokens=value)

    async def test_lost_cache_scope_rejected(self):
        engine = Transport(Model.QWEN)
        backend = VLLM(Model.QWEN, engine, 1)
        with patch.dict(sys.modules, {
            "vllm.renderers.inputs.preprocess": NS(parse_model_prompt=lambda cfg, raw: raw)
        }):
            async def render(*args, **kwargs):
                return [{}]
            engine.render_cmpl_async = render
            with self.assertRaisesRegex(RuntimeError, "cache scope"):
                await render_prompt(engine, backend.template.update("edit", None), 1, "private")
