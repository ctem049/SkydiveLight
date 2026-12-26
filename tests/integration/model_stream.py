"""Shared synthetic token source for transport and CLI interoperation tests."""

import asyncio
from contextlib import aclosing, asynccontextmanager
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from inference.models import Model
from tests.engine.test_features import ProcessorOnly
from tests.engine.public_fixtures import wire
from tests.engine.test_public_session import Codec, Feed


class ConversationCodec(Codec):
    """Exercise string system messages and mixed image/text history together."""

    def apply_chat_template(self, messages, **kwargs):
        def parts(value):
            if isinstance(value, str):
                return [{"type": "text", "text": value}]
            return value
        normalized = [dict(m, content=parts(m["content"])) if m["role"] == "user"
                      else m for m in messages]
        return super().apply_chat_template(normalized, **kwargs)


class Script(Feed):
    """A public cut with the last click attached to the previous revision."""

    def __init__(self, model):
        super().__init__(model)
        self.tokenizer = ConversationCodec(model)
        if model == Model.QWEN:
            self.click = ("<tool_call><function=click><parameter=x>10</parameter>"
                          "<parameter=y>20</parameter></function></tool_call>")
        else:
            self.click = ('<｜DSML｜ calls><｜DSML｜ invoke name="click">'
                          '<｜DSML｜ parameter name="x" string="false">10</｜DSML｜ parameter>'
                          '<｜DSML｜ parameter name="y" string="false">20</｜DSML｜ parameter>'
                          '</｜DSML｜ invoke></｜DSML｜ calls>')
        self.native_calls = {self.click: ("click", {"x": 10, "y": 20})}

    def desktop(self, head, tail=""):
        first, end = wire(self.model, name="js", field="code", value=head)
        self.native_calls[first + tail + end] = ("js", {"code": head + tail})
        return first, tail + end

    def plan(self):
        steps = [{"step": "Inspect the synthetic target", "status": "in_progress"}]
        body = "".join(wire(self.model, name="update_plan", field="plan", value=json.dumps(steps)))
        body = body.replace('string="true"', 'string="false"')
        self.native_calls[body] = ("update_plan", {"plan": steps})
        return body

    def wait_call(self):
        return "".join(self.desktop("wait()"))

    def structured_wait(self):
        body = ("<tool_call><function=wait_for_observation></function></tool_call>"
                if self.model is Model.QWEN else
                '<｜DSML｜ calls><｜DSML｜ invoke name="wait_for_observation">'
                '</｜DSML｜ invoke></｜DSML｜ calls>')
        self.native_calls[body] = ("wait_for_observation", {})
        return body

    def final_calls(self, text):
        matches = []
        for envelope, parsed in self.native_calls.items():
            start = 0
            while (at := text.find(envelope, start)) >= 0:
                matches.append((at, parsed))
                start = at + len(envelope)
        return [parsed for _, parsed in sorted(matches)]

    def literal(self, name, head, tail):
        first, end = wire(self.model, name=name, value=head)
        self.native_calls[first + tail + end] = (name, {"text": head + tail})
        return first, tail + end

    async def generate(self, *args, **kwargs):
        async with aclosing(super().generate(*args, **kwargs)) as source:
            async for result in source:
                item, = result.outputs
                if item.stop_reason == "skydivelight:continue:1":
                    item.token_ids = self.ids("</think>" + self.click)
                    item.stop_reason += '|["public",[],[],0]'
                yield result


@asynccontextmanager
async def transport(model, timeout=5):
    script = Script(model)
    modules = {
        "vllm": NS(SamplingParams=NS),
        "vllm.engine.protocol": NS(StreamingInput=NS),
        "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta", FINAL_ONLY="final")),
        "vllm.renderers.inputs.preprocess": NS(parse_model_prompt=lambda cfg, raw: raw),
        "vllm.multimodal.cache.base": NS(MultiModalProcessorOnlyCache=ProcessorOnly),
        "vllm.multimodal.inputs": NS(MultiModalKwargsItems=dict),
        "PIL": NS(Image=NS(frombytes=lambda mode, size, data: size)),
    }
    with patch.dict(sys.modules, modules), patch(
        "inference.vllm_backend.parser.native_parser",
        return_value=(script.native_calls.__getitem__, script.final_calls),
    ):
        async with asyncio.timeout(timeout):
            yield script
