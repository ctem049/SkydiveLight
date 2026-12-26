"""Transport a small continuation edit through vLLM's existing chunk stop reason."""

import json

from ..api import StreamPolicy
from ..models import Model, SYNTAX
from ..models.output import Reader
from ..runtime.continuation import Edit

BOUNDARY = "skydivelight:continue:"


def marker(revision: int, edit: Edit) -> str:
    value = BOUNDARY + str(revision)
    if edit.kind == "thinking":
        return value
    return value + "|" + json.dumps(
        [edit.kind, edit.closure, edit.notice, edit.tail], separators=(",", ":")
    )


def unpack(reason) -> tuple[int | None, Edit]:
    if not isinstance(reason, str) or not reason.startswith(BOUNDARY):
        return None, Edit()
    rev, sep, raw = reason.removeprefix(BOUNDARY).partition("|")
    if not (rev.isascii() and rev.isdecimal() and len(rev) <= 18 and rev[0] != "0"):
        raise RuntimeError("unexpected revision marker")
    if not sep:
        return int(rev), Edit()
    try:
        if len(raw) > 4096:
            raise ValueError
        kind, closure, notice, tail = json.loads(raw)
        if (kind not in ("public", "say", "type", "discarded")
                or type(tail) is not int or tail < 0
                or not isinstance(closure, list) or not isinstance(notice, list)
                or any(type(i) is not int or i < 0 for i in closure + notice)
                or (kind == "public" and (notice or tail))
                or (kind == "discarded" and (closure or not notice or not tail))
                or (kind in ("say", "type") and not (closure and notice and tail))):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise RuntimeError("unexpected revision marker") from exc
    return int(rev), Edit(kind, tuple(closure), tuple(notice), tail)


def public_edit(tokenizer, args, reader: Reader, suffix, *, expired: bool | None = None) -> Edit | None:
    """Only a timed, expired observation may abandon an incomplete ordinary call."""
    decision = reader.cut()
    if decision is None:
        if not expired or not reader.group:
            return None
        kind, end = "discarded", ""
    else:
        kind, end = decision
        if kind == "public":
            return Edit(kind, tuple(tokenizer.encode(end, add_special_tokens=False)) if end else ())
        if kind == "say" and expired is False:
            # Live typing may yield early. A caption has until the periodic deadline.
            return None
    closure = tuple(tokenizer.encode(end, add_special_tokens=False)) if end else ()
    try:
        tail = list(reversed(suffix)).index(args["end_user"]) + 1
    except ValueError:
        return None
    if kind == "discarded":
        # Keep accepted IDs. Never synthesize arguments or convert this fragment into a call.
        message = ("\nThe unfinished remainder was discarded without submission. Closed actions in the same "
                   "call and streamed text may already have been delivered. Check feedback. Do not repeat them.")
    else:
        message = (f"\nThe preceding {kind} was interrupted before completion. "
                   "Its prefix may already have been delivered. Do not repeat it.")
    notice = tuple(tokenizer.encode(message, add_special_tokens=False))
    return Edit(kind, closure, notice, tail)


def new_reader(tokenizer, args):
    return Reader(tokenizer, SYNTAX[Model(args["profile"])],
                  args["begin"], args["close"], args["eos"], args.get("opens"),
                  streams=StreamPolicy(args["stream_names"], args.get("stream_kinds")))
