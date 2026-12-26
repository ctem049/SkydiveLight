"""Use the installed vLLM parser for complete calls. Do not reimplement type coercion."""

import json

from ..api import StreamPolicy
from ..models import Model, SYNTAX
from ..models.output import Output, Reader


def native_parser(template, tools):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    if template.model is Model.QWEN:
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser as Parser
    else:
        from vllm.tool_parsers.deepseekv41_engine_tool_parser import (
            DeepSeekV41EngineToolParser as Parser,
        )

    request = ChatCompletionRequest(
        model=template.model.value, messages=[{"role": "user", "content": ""}],
        tools=list(tools), tool_choice="auto",
    )
    parser = Parser(template.tokenizer, request.tools)

    def parse(text):
        parsed = parser.extract_tool_calls(text, request)
        if not parsed.tools_called or len(parsed.tool_calls) != 1 or (parsed.content or "").strip():
            raise ValueError("expected exactly one native tool call")
        call = parsed.tool_calls[0].function
        return call.name, json.loads(call.arguments)

    def parse_all(text):
        # No early parser state, argument objects or synthetic model IDs are reused.
        result = Parser(template.tokenizer, request.tools).extract_tool_calls(text, request)
        if not result.tools_called or not result.tool_calls:
            raise ValueError("final native parse lost calls")
        return [(call.function.name, json.loads(call.function.arguments))
                for call in result.tool_calls]

    return parse, parse_all


def public_output(template, tools, opens, *, streams=StreamPolicy()):
    names = {t["function"]["name"] for t in tools}
    if len(names) != len(tools):
        raise ValueError("duplicate tool name")
    reader = Reader(template.tokenizer, SYNTAX[template.model],
                    template.begin, template.end, template.eos, opens, streams=streams)
    parse, parse_all = native_parser(template, tools) if tools else (None, None)
    return Output(reader, names, parse, parse_all=parse_all)
