"""One retained model prefix per session. Never expose private tokens to the Harness."""

from collections.abc import Sequence
from dataclasses import dataclass
from secrets import token_hex
from hashlib import sha256
import json

from ..api import HistoryRef, HistoryUnavailable
from ..models.base import Prompt


@dataclass(frozen=True, slots=True, eq=False)
class Segment:
    """An immutable turn. Only a cold restart needs to flatten the chain."""

    prompt: Prompt
    previous: "Segment | None"

    def restart(self, addition: Prompt) -> Prompt:
        chunks = []
        item = self
        while item is not None:
            chunks.append(item.prompt)
            item = item.previous
        chunks.reverse()
        images = tuple(image for chunk in chunks for image in chunk.images)
        chunks.append(addition)
        return Prompt(tuple(token for chunk in chunks for token in chunk.ids),
                      images + addition.images, len(images))


@dataclass(frozen=True, slots=True)
class Prefix:
    ref: HistoryRef
    prompt: Prompt
    tools: tuple[dict, ...]
    seed: tuple[dict, ...] | None
    calls: tuple[str, ...]
    previous: Segment | None = None

    def receipts(self, results):
        """Freeze the CLI acknowledgements before yielding to any other task."""
        if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
            raise ValueError("expected an ordered sequence of tool results")
        if len(results) != len(self.calls):
            raise ValueError("expected one result for each committed call")
        checked = []
        for key, item in zip(self.calls, results, strict=True):
            if (not isinstance(item, dict) or item.get("role") != "tool"
                    or item.get("tool_call_id") != key or not isinstance(item.get("content"), str)):
                raise ValueError("invalid, duplicate or out-of-order tool result")
            checked.append(dict(role="tool", tool_call_id=key, content=item["content"]))
        return checked


def signature(prompt, tools, seed, calls):
    # Keep the immutable token tuple itself. Equal-by-identity on the usual path
    # avoids copying and re-hashing up to a million integers on every continuation.
    h = sha256()
    frames = [(im.seq, im.cache_key("")) for im in prompt.images]
    h.update(json.dumps([frames, tools, seed, calls], ensure_ascii=False,
                        sort_keys=True, separators=(",", ":")).encode())
    return prompt.ids, prompt.reusable_images, h.digest()


class History:
    def __init__(self):
        self._latest: Prefix | None = None

    def invalidate(self):
        self._latest = self._signature = None

    def store(self, prompt: Prompt, tools, *, seed=None, calls=(), previous=None, frame_seq=None) -> HistoryRef:
        seq = prompt.images[-1].seq if prompt.images else frame_seq
        ref = HistoryRef(token_hex(24), seq)
        self._latest = Prefix(ref, prompt, tools, seed, tuple(calls), previous)
        self._signature = (previous, signature(prompt, tools, seed, self._latest.calls))
        return ref

    def resolve(self, ref: HistoryRef, *, prepared: bool) -> Prefix:
        item = self._latest
        if (not isinstance(ref, HistoryRef) or item is None or item.ref != ref
                or (item.seed is not None) != prepared):
            raise HistoryUnavailable("foreign, expired or wrong-kind history reference")
        if (item.previous, signature(item.prompt, item.tools, item.seed, item.calls)) != self._signature:
            self.invalidate()
            raise HistoryUnavailable("retained prefix mismatch")
        return item


class Recording:
    """Keep unexpanded model IDs, in renderer order, without copying every prior turn per token."""

    def __init__(self, initial):
        self.initial = initial
        self.suffix = []
        self.images = []
        self.proposal = None

    def accept(self, sample):
        self.suffix.extend(sample.token_ids)
        if sample.next_revision is not None:
            if isinstance(self.proposal, Prompt):
                self.suffix.extend(sample.edit.apply(self.proposal.ids))
                self.images.extend(self.proposal.images)
            self.proposal = None

    def complete(self, eos: int | None) -> Prompt | None:
        if (not isinstance(self.initial, Prompt) or not self.suffix
                or self.suffix[-1] != eos):
            return None
        return Prompt(self.initial.ids + tuple(self.suffix),
                      self.initial.images + tuple(self.images))
