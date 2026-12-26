"""One ordered device invocation, its accepted fragments and bounded replay evidence."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from hashlib import blake2s
import json

from shared.actions.commands import Command, Text, Timeline
from shared.actions.identity import action_number
from shared.actions.keys import ALL_MODIFIERS
from shared.events import Action, ActionProgress, FollowingAction, Receipt

from .contract import Key
from .runner import Job, Press, receipt


def fingerprint(action):
    """Retain identity digests only, never completed input text."""
    return blake2s(repr(action).encode("utf-8"), digest_size=16).digest()


def fragment(action):
    return action.phase, action.offset


def owned_releases(steps: tuple[Command, ...], presses: dict[Key, Press]) -> dict[Key, Press]:
    """Reserve only immediate, pure releases of distinct, currently owned edges."""
    targets = []
    for step in steps:
        if isinstance(step, Timeline):
            for motion in step.motions:
                if motion.kind == "release" and len(steps) == len(step.motions) == 1:
                    return presses.copy()
                if motion.kind != "up" or motion.offset:
                    return {}
                targets.append(motion.control)
        elif step.name in ("keyup", "mouseup") and not getattr(step, "point", None):
            targets.append(step.edge)
        else:
            return {}
    if len(set(targets)) != len(targets) or not presses.keys() >= set(targets):
        return {}
    return {key: presses[key] for key in targets}


def text_bytes(steps):
    return sum(len(s.text.encode()) for s in steps if isinstance(s, Text))


def empty_terminal(action):
    return (action.phase in ("commit", "cut") and type(action.arguments_json) is str
            and len(action.arguments_json) <= 1048576 and json.loads(action.arguments_json) == {})


@dataclass(slots=True)
class TextStream:
    settings: Text
    chunks: list[str] = field(default_factory=list)
    following: tuple[Command, ...] = ()
    offset: int = 0
    byte_count: int = 0
    # Nonzero only after a successful device submission. Measured after local typing.
    idle_until_ns: int = 0
    sealed: bool = False
    reason: str = ""

    @staticmethod
    def settings_for(step: Text):
        delay = step.delay_ms if step.delay_ms is not None else 2
        return replace(step, text="", delay_ms=delay)

    def seal(self, reason):
        if not self.sealed:
            self.sealed = True
            self.reason = reason

    def accept(self, action: Action, steps, size, budget):
        """Only contiguous, policy-consistent text may extend an accepted prefix."""
        compound = action.name == "sequence" and action.phase == "commit"
        if (self.sealed or (not compound and action.name != "type") or action.offset != self.offset
                or action.phase not in ("begin", "append", "commit", "cut")
                or (action.phase == "begin") != (self.offset == 0)):
            raise ValueError("invalid typing boundary")
        if steps:
            step = steps[0]
            if (step.name != "type" or step.batch_start or compound != (len(steps) > 1)
                    or action.phase == "cut" or self.settings_for(step) != self.settings):
                raise ValueError("typing policy changed")
            text = step.text
            if (self.offset + len(text) > 65536 or self.byte_count + size > 100000
                    or size > budget):
                raise BufferError("typing capacity")
            if text:
                self.chunks.append(text)
            self.following = steps[1:]
            self.offset += len(text)
            self.byte_count += size
        elif compound or action.phase not in ("commit", "cut"):
            raise ValueError("empty typing fragment")
        if action.phase in ("commit", "cut"):
            self.seal("typing cut" if action.phase == "cut" else "")

    def take(self):
        """Detach all accumulated deltas. They still count toward the in-flight budget."""
        chunks, self.chunks = self.chunks, []
        return chunks


@dataclass(slots=True)
class InputChain:
    """Local state shared by siblings. Retains no command text or job references."""
    failed: bool = False
    confirming: int = 0
    origin_ns: int | None = None
    focus: object = None


@dataclass(slots=True)
class Work:
    job: Job
    stream: TextStream | None = None
    pending: int = 0
    hashes: dict = field(default_factory=dict)
    progress: ActionProgress | None = None
    conflict: bool = False
    releases: dict[Key, Press] = field(default_factory=dict)
    reserved: bool = False
    chain: InputChain = field(default_factory=InputChain)

    @property
    def relative_offset(self):
        action = self.job.action
        if (isinstance(action, FollowingAction) and action.same_clock and
                len(self.program) == 1 and isinstance(self.program[0], Timeline)):
            return self.program[0].motions[0].offset
        return None

    def owns_releases(self, presses):
        return bool(self.releases) and all(presses.get(k) is p for k, p in self.releases.items())

    def independent_release(self, presses):
        """A sibling can never pass an earlier command in its own program."""
        return not isinstance(self.job.action, FollowingAction) and self.owns_releases(presses)

    def may_pass(self, suspended, presses):
        """No sibling, replacement press or delayed up may bypass an unfinished command."""
        if not self.independent_release(presses):
            return False
        if suspended is None:
            # Only a release of the original timer may pass a blocked timeline.
            return all(p.owner is not None for p in self.releases.values())
        if self.job.action.basis.request_id == suspended.job.action.basis.request_id:
            return False
        if self.scoped_release:
            return True
        steps = self.job.steps
        return (len(steps) == 1 and steps[0].name in ("keyup", "mouseup")
                and not steps[0].delay_ms and not getattr(steps[0], "clearmodifiers", False)
                and not ALL_MODIFIERS.intersection(self.releases))

    @property
    def scoped_release(self):
        return (self.reserved and len(self.job.steps) == 1 and isinstance(self.job.steps[0], Timeline)
                and self.job.steps[0].motions[0].kind == "release")

    @property
    def program(self):
        return self.stream.following if self.stream else self.job.steps

    @property
    def timed(self):
        return any(isinstance(step, Timeline) for step in self.program)

    @property
    def standalone_timeline(self):
        # A sequence containing even a single timer retains its serial envelope.
        return self.job.action.name == "timeline"

    @property
    def total(self):
        return int(self.stream is not None) + sum(step.count for step in self.program)

    def duplicate(self, packet, digest):
        return self.hashes.get(fragment(packet)) == digest

    def continuation(self, packet):
        """An active ID can extend only the original invocation, never change its basis."""
        first = self.job.action
        allowed = (packet.name == "type" or packet.phase == "commit" and packet.name == "sequence")
        if (self.stream and not self.stream.sealed and first.basis == packet.basis
                and first.generation == packet.generation and allowed):
            return True
        self.interrupt("typing conflict")
        return False

    def interrupt(self, reason):
        if self.stream is not None:
            self.stream.seal(reason)
        self.conflict = True

    def accept(self, packet, digest, steps, size, budget):
        if self.stream:
            self.stream.accept(packet, steps, size, budget)
        elif size > budget:
            raise BufferError("input capacity")
        self.pending += size
        self.hashes[fragment(packet)] = digest

    def chunk(self, parts):
        part = replace(self.stream.settings, text="".join(parts))
        return replace(self.job, steps=(part,))


class Replay:
    """Opening op/N is ordered per grant. Later fragments may target any active call."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.latest = 0
        self.recent = OrderedDict()
        self.size = 0

    def retired(self, packet, digest):
        """Return the prior receipt or a refusal. Only new numbers pass through."""
        label = packet.action_id
        try:
            number = action_number(label)
        except ValueError:
            return receipt(packet, "not_sent", "invalid action number")
        record = self.recent.get(label)
        if record:
            result, hashes = record
            if hashes.get(fragment(packet)) == digest:
                return result
            return receipt(packet, "unknown", "conflicting action replay, not executed")
        if number <= self.latest:
            return receipt(packet, "unknown", "retired action, receipt unavailable")
        self.latest = number
        return None

    def remember(self, result: Receipt, hashes):
        self.recent[result.action_id] = result, hashes
        self.size += len(hashes)
        # Bound aggregate digest storage even with one-character streams.
        while len(self.recent) > self.capacity or self.size > 65537:
            _, (_, expired) = self.recent.popitem(last=False)
            self.size -= len(expired)
