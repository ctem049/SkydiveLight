"""Serialize CLI tool receipts without serializing inference or desktop input."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
import json

from inference.api import ToolFragment

from ..tool import Tool
from .bridge import Bridge, verify
from .transport import CLI, connect


@asynccontextmanager
async def open_bridge(settings: CLI, task: str):
    async with connect(settings, task) as provider:
        bridge = Bridge(provider)
        initial = await bridge.next_request()
        verify(initial, ())
        supplied = [p for m in initial if m.get("role") == "user" for p in m.get("content", [])]
        if (not any(p.get("text", "").strip() == task.strip() for p in supplied)
                or any(p.get("type") == "input_image" for p in supplied)):
            raise ValueError("unexpected CLI task or image")
        yield bridge


@dataclass(frozen=True, slots=True)
class Receipt:
    tool: Tool
    text: str

    def message(self):
        return {"role": "tool", "tool_call_id": self.tool.call_id, "content": self.text}


def usage(inputs=0, outputs=0):
    return dict(input_tokens=inputs, output_tokens=outputs, total_tokens=inputs + outputs)


class Standby:
    """A private CLI segment. No request is issued on behalf of the model while warming."""
    def __init__(self, factory, cli, task):
        self.resources = AsyncExitStack()
        self.ready = asyncio.create_task(
            self.resources.enter_async_context(factory(cli, task)))

    async def prepare(self, previous):
        bridge = await self.ready
        if bridge.plan_tool != previous.bridge.plan_tool:
            raise ValueError("CLI declarations changed during compaction")
        agent = SessionAgent(bridge)
        self.resources.push_async_callback(agent.close)
        await agent.inherit(previous)
        return agent

    async def close(self):
        self.ready.cancel()
        await asyncio.gather(self.ready, return_exceptions=True)
        await self.resources.aclose()


class SessionAgent:
    """One CLI for the current segment. Only the opaque ticket reaches the MCP."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.calls = {}
        self.tail = None
        self.used = set()
        self.account = usage()
        self.plan = None
        # Only a CLI-only renewal continues an already accounted model history.
        # A new task or an adopted compacted session starts at zero.
        self.context_base = 0

    def publish(self, fragment: ToolFragment, error: str | None = None):
        if fragment.phase != "commit" or not fragment.call_id:
            raise ValueError("expected completed tool")
        tool = Tool(fragment.revision, fragment.call_id, fragment.name, fragment.arguments_json)
        if tool.call_id in self.used:
            raise ValueError("duplicate model tool ID")
        self.used.add(tool.call_id)
        self.tail = asyncio.create_task(self._exchange(self.tail, tool, error))
        self.calls[tool.call_id] = self.tail

    async def _exchange(self, previous, tool, error):
        if previous is not None:
            await previous
        cid = tool.call_id
        note = error or "-"
        counts, self.account = self.account, usage()
        if tool.name == "update_plan" and not error:
            note = await self.bridge.plan(cid, json.loads(tool.arguments), counts)
            counts = usage()
            error = note != "Plan updated"
            if not error:
                self.plan = tool.arguments
            cid = "plan_receipt_" + cid
            while cid in self.used:
                cid += "_"
            self.used.add(cid)
        await self.bridge.ticket(cid, note, bool(error), counts)
        return Receipt(tool, "" if note == "-" else note)

    async def inherit(self, previous):
        """Only replay checked CLI plan state. Never replay a device ticket."""
        self.used = previous.used.copy()
        if previous.plan is not None:
            cid = "restore_plan"
            while cid in self.used:
                cid += "_"
            self.used.add(cid)
            note = await self.bridge.plan(cid, json.loads(previous.plan), usage())
            if note != "Plan updated":
                raise ValueError("could not restore the active plan")
            self.plan = previous.plan

    async def settle(self, result):
        """Only a checked turn can supply results to a later request."""
        if result and tuple(self.calls) != result.committed_calls:
            raise ValueError("terminal tool IDs do not match the CLI submissions")
        if self.tail:
            await self.tail
        receipts = tuple(task.result() for task in self.calls.values())
        self.tail = None
        self.calls.clear()
        if result and result.context_tokens is not None:
            # The context already includes prior turns. Only the latest snapshot
            # belongs on the next CLI exchange, even if no early tool consumed it.
            generated = result.generated_tokens
            if result.context_tokens < self.context_base:
                # A shorter reconstructed history no longer contains the full prefix.
                self.context_base = 0
            inputs = max(0, result.context_tokens - self.context_base - generated)
            self.account = usage(inputs, generated)
        return receipts

    async def missing_call(self, request_id: str, note: str):
        """Record a CLI error without inventing a model function call or a device action."""
        cid = "missing_tool_" + request_id
        if cid in self.used:
            raise ValueError("duplicate fallback ticket")
        self.used.add(cid)
        await self.bridge.ticket(cid, note, True, self.account)
        self.account = usage()

    async def close(self):
        for task in self.calls.values():
            task.cancel()
        await asyncio.gather(*self.calls.values(), return_exceptions=True)
        self.calls.clear()
        self.tail = None
