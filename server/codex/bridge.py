"""The only Responses outputs this provider can produce are plans, tickets and text."""

import asyncio
from copy import deepcopy
from dataclasses import dataclass
import json
import re
from secrets import token_hex

from .transport import Provider


def encode(item, usage):
    response = dict(id="resp_" + token_hex(12), object="response", status="in_progress", output=[])
    message = item["type"] == "message"
    empty = dict(content=[]) if message else dict(arguments="")
    events = [
        dict(type="response.created", response=response),
        dict(type="response.output_item.added", output_index=0,
             item=dict(item, status="in_progress", **empty)),
    ]
    if message:
        events.append(dict(type="response.output_text.delta", item_id=item["id"],
                           content_index=0, output_index=0, delta=item["content"][0]["text"]))
    events.extend([
        dict(type="response.output_item.done", output_index=0, item=item),
        dict(type="response.completed",
             response=dict(response, status="completed", output=[item], usage=usage)),
    ])
    return b"".join(b"data: " + json.dumps(dict(event, sequence_number=i)).encode() + b"\n\n"
                    for i, event in enumerate(events))


def text_result(output, error):
    if isinstance(output, str) and output.startswith("Wall time:"):
        match = re.fullmatch(r"Wall time: \d+(?:\.\d+)? seconds\nOutput:\n(\[.*\])\s*", output, re.S)
        if not match:
            raise ValueError("unexpected CLI tool result")
        output = json.loads(match[1])
    if isinstance(output, str) and output.startswith("{"):
        wrapped = json.loads(output)
        if wrapped.get("isError", False) is not error:
            raise ValueError("MCP result status changed")
        output = wrapped["content"]
    if isinstance(output, list):
        if len(output) != 1 or output[0].get("type") not in ("input_text", "text"):
            raise ValueError("expected one text receipt")
        output = output[0]["text"]
    if not isinstance(output, str):
        raise ValueError("invalid tool result")
    return output


def declarations(tools):
    """Do not expose auxiliary CLI tools (in particular the local shell) to the model."""
    plans = [tool for tool in tools if tool.get("type") == "function"
             and tool.get("name") == "update_plan"]
    flat = any(t.get("name") == "mcp__skydivelight__desktop" and t["type"] == "function" for t in tools)
    nested = any(t.get("name") == "mcp__skydivelight" and t["type"] == "namespace"
                 and any(x.get("name") == "desktop" and x["type"] == "function"
                         for x in t["tools"]) for t in tools)
    if len(plans) != 1 or flat == nested:
        raise ValueError("Codex must expose native update_plan and one skydivelight desktop MCP tool")
    plan = plans[0]
    if "plan" not in plan.get("parameters", {}).get("properties", {}):
        raise ValueError("native plan schema lacks plan")
    function = {k: deepcopy(plan[k]) for k in ("name", "description", "parameters", "strict")
                if k in plan}
    return {"type": "function", "function": function}, nested


@dataclass(frozen=True)
class Exchange:
    call_id: str
    name: str
    arguments: dict
    result: str
    error: bool


def verify(items, exchanges):
    """Check every echoed CLI call and result, including preceding turns."""
    if any(str(x.get("type", "")).endswith(("_call", "_call_output"))
           and x["type"] not in ("function_call", "function_call_output") for x in items):
        raise ValueError("unexpected CLI call type")
    trace = [x for x in items if x.get("type") in ("function_call", "function_call_output")]
    if len(trace) != 2 * len(exchanges):
        raise ValueError("missing or extra CLI tool entry")
    for expected, call, result in zip(exchanges, trace[::2], trace[1::2], strict=True):
        namespace = "mcp__skydivelight" if expected.name == "desktop" else None
        if (call.get("type") != "function_call" or result.get("type") != "function_call_output"
                or call.get("name") != expected.name or call.get("call_id") != expected.call_id
                or call.get("namespace") != namespace
                or result.get("call_id") != expected.call_id
                or json.loads(call["arguments"]) != expected.arguments
                or text_result(result["output"], expected.error) != expected.result):
            raise ValueError("CLI call or receipt changed")


class Bridge:
    def __init__(self, provider: Provider):
        self.provider = provider
        self.exchanges = []
        self.ids = set()
        self.pending = None
        self.plan_tool = None

    async def next_request(self):
        request = await self.provider.receive("responses")
        data = request.data
        if data["model"] != self.provider.settings.alias:
            raise ValueError("wrong CLI identity")
        plan, nested = declarations(data["tools"])
        if self.plan_tool and (plan != self.plan_tool or nested != self.nested):
            raise ValueError("changed CLI tools")
        self.plan_tool, self.nested = plan, nested
        self.pending = request
        return data["input"]

    def _send(self, call_id, name, args, usage):
        if not call_id or call_id in self.ids:
            raise ValueError("duplicate CLI call")
        self.ids.add(call_id)
        item = dict(type="function_call", id="fc_" + token_hex(12),
                    call_id=call_id, name=name, status="completed",
                    arguments=json.dumps(args, ensure_ascii=False))
        if name == "desktop":
            item["namespace"] = "mcp__skydivelight"
        self.pending.answer(encode(item, usage))
        self.pending = None

    async def plan(self, call_id, args, usage):
        self._send(call_id, "update_plan", args, usage)
        items = await self.next_request()
        results = [x["output"] for x in items if x.get("type") == "function_call_output"
                   and x.get("call_id") == call_id]
        if len(results) != 1 or not isinstance(results[0], str):
            raise ValueError("missing native plan result")
        note = results[0]
        self.exchanges.append(Exchange(call_id, "update_plan", args, note, note != "Plan updated"))
        verify(items, self.exchanges)
        return note

    async def ticket(self, call_id, note, error, usage):
        name = "desktop" if self.nested else "mcp__skydivelight__desktop"
        args = {"ticket": token_hex(24)}
        self._send(call_id, name, args, usage)
        request = await self.provider.receive("mcp")
        if request.data != args:
            raise ValueError("wrong desktop ticket")
        request.answer(json.dumps({"content": [{"type": "text", "text": note}],
                                   "isError": error}).encode())
        self.exchanges.append(Exchange(call_id, name, args, note, error))
        verify(await self.next_request(), self.exchanges)

    async def finish(self, text, usage):
        item = dict(type="message", role="assistant", status="completed", id="msg_" + token_hex(12),
                    content=[dict(type="output_text", text=text, annotations=[])])
        self.pending.answer(encode(item, usage))
        self.pending = None
        async with asyncio.timeout(self.provider.settings.timeout):
            if await self.provider.exited != 0:
                raise ConnectionError("Codex failed to finish")
