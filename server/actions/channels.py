"""Independent single-consumer FIFOs. All mutations run on the grant's event loop."""

import asyncio
from collections import Counter, deque
from dataclasses import dataclass
from itertools import count

from shared.events import Action
from shared.protocol.captions import merge_caption


@dataclass(frozen=True)
class Capacity:
    inputs: int = 8
    displays: int = 48

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.inputs, self.displays)):
            raise ValueError("command capacities must be positive integers")


class Lane:
    def __init__(self, limit):
        self.limit = limit
        self.items = deque()
        self.ready = asyncio.Event()
        self.busy = False
        self._open = None
        self._slots = Counter()

    def finish(self, *, failed=False):
        self.busy = False
        if failed:
            self.items.clear()
            self._slots.clear()
            self._open = None

    def full(self):
        if self._slots:
            return len(self._slots) + int(bool(self.busy) and self.busy not in self._slots) >= self.limit
        return len(self.items) + int(bool(self.busy)) >= self.limit

    def pop(self):
        item = self.items.popleft()[1]
        if isinstance(item[1], Action):
            key = item[1].action_id
            self._slots[key] -= 1
            if not self._slots[key]:
                del self._slots[key]
        return item

    async def take(self):
        while not self.items:
            self.ready.clear()
            await self.ready.wait()
        call_id = self.items[0][2]
        item = self.pop()
        # Only the transport consumer needs the latest snapshot. Raw consumers
        # of Channels.get() still receive the original incremental tool events.
        while self.items and not isinstance(item[1], Action) and item[1].kind == "caption":
            _, (generation, update), next_id = self.items[0]
            if generation != item[0] or next_id != call_id:
                break
            merged = merge_caption(item[1], update)
            if merged is None:
                break
            self.pop()
            item = generation, merged
        self.busy = item[1].action_id if isinstance(item[1], Action) else True
        return item


class Channels:
    def __init__(self, capacity, actions):
        self.input = Lane(capacity.inputs)
        self.overlay = Lane(capacity.displays)
        self.actions = actions
        self.serial = count()
        self.ready = asyncio.Event()

    def put_nowait(self, item, *, call_id=None):
        _, command = item
        lane = self.input if isinstance(command, Action) else self.overlay
        if lane is self.input:
            if command.name == "clear_queue":
                # Keep the in-flight packet ahead of this ordered barrier. Pending
                # packets have not entered transport and get truthful unsent receipts.
                self.discard("queue cleared by model")
            elif command.phase in ("append", "commit", "cut"):
                if command.action_id != lane._open:
                    raise ValueError("orphan text continuation")
            elif lane.full():
                raise asyncio.QueueFull
            if command.phase == "begin":
                if lane._open is not None:
                    raise ValueError("overlapping text calls")
                lane._open = command.action_id
            if command.phase in ("commit", "cut"):
                lane._open = None
        if lane is self.overlay and len(lane.items) >= lane.limit:
            # Preserve distinct calls. A say snapshot replaces earlier previews,
            # while public content is incremental and needs concatenation.
            _, (last_gen, last), last_id = lane.items[-1]
            if last_id == call_id and last_gen == item[0]:
                merged = merge_caption(last, command)
                if merged:
                    lane.items.pop()
                    item = (last_gen, merged)
            if len(lane.items) >= lane.limit:
                keep_clear = lane.items[0][1][1].kind == "clear"
                if keep_clear and lane.limit == 1 and command.kind != "clear":
                    self.actions.display_error("display queue full, pending clear retained")
                    return False
                del lane.items[1 if keep_clear and lane.limit > 1 else 0]
                self.actions.display_error("display queue full, stale display not sent")
        if lane is self.input:
            lane._slots[command.action_id] += 1
        lane.items.append((next(self.serial), item, call_id))
        lane.ready.set()
        self.ready.set()
        return True

    def discard(self, reason, *, overlays=False):
        self.input._open = None
        while self.input.items:
            generation, action = self.input.pop()
            self.actions.not_sent(action, reason)
        if overlays:
            self.overlay.items.clear()

    def qsize(self):
        return len(self.input.items) + len(self.overlay.items)

    def empty(self):
        return not self.qsize()

    async def get(self):
        """Combined consumer for standalone tools that drain in publication order."""
        while self.empty():
            self.ready.clear()
            await self.ready.wait()
        lane = min((q for q in (self.input, self.overlay) if q.items),
                   key=lambda q: q.items[0][0])
        item = lane.pop()
        if isinstance(item[1], Action):
            self.actions.dispatched(item[1])
        return item
