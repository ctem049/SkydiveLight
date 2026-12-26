"""Shared streaming text rules. Only the server can authorize a complete program."""
from dataclasses import dataclass
import re

from .js_literal import literal_prefix
from .statements import STATEMENT_ARGUMENT


@dataclass(frozen=True, slots=True)
class Literal:
    name: str
    stream: str
    value: str
    delay_ms: int | None
    clear_modifiers: bool = False


def literal(
    name: str, field: str, value: str, *, closed: bool, previous: Literal | None = None,
    preview: bool = False,
) -> Literal | None:
    if (name, field) == STATEMENT_ARGUMENT:
        result = literal_prefix(value, closed=closed, preview=not closed)
        return Literal(name, result[0], result[1], None) if result else None
    if name in ("type", "say") and field == "text":
        stream = name
        if preview and stream == "say":
            # Keep trailing whitespace private until native conversion confirms it.
            value = re.split(r"<(?![\s0-9=])|｜DSML｜", value, 1)[0].rstrip(" \n\t")
    else:
        return None
    if not 0 < len(value) <= (2048 if stream == "say" else 32768):
        return None
    checked = 0
    if (previous and previous.name == name
            and value.startswith(previous.value)):
        # Preserve overlap for delimiters spanning two decoder batches.
        checked = max(0, len(previous.value) - len("｜DSML｜"))
    new = value[checked:]
    if re.search(r"<(?![\s0-9=])", new) or "\ufffd" in new or "｜DSML｜" in new:
        return None
    if any(not c.isprintable() and c not in "\n\t" for c in new):
        return None
    return Literal(name, stream, value, None)


def complete(name: str, args: dict, previous: Literal | None) -> Literal | None:
    """Resolve a closed, natively parsed argument against any published prefix."""
    if len(args) != 1:
        return None
    field, data = next(iter(args.items()))
    if isinstance(data, str):
        value = literal(name, field, data, closed=True)
        if value:
            return value
    if not previous or previous.name != name:
        return None
    if name == "say" and field == "text" and isinstance(data, str) and data.startswith(previous.value):
        # A comparison sign can end a safe preview. Send the verified full caption.
        return previous
    return None


def closing(name: str, field: str, raw: str, content, *, markup_started: bool) -> tuple[Literal, str] | None:
    """Return only the missing delimiters of a single literal. Never extend a program."""
    if (name, field) == STATEMENT_ARGUMENT:
        candidate = literal_prefix(content(raw))
        if not candidate or (markup_started and candidate[2]):
            return None
        kind, text, suffix = candidate
        return Literal(name, kind, text, None), suffix
    value = literal(name, field, content(raw), closed=False)
    if not value:
        return None
    return value, ""
