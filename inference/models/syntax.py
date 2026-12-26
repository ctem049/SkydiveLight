"""Envelope checks shared by public output and optional scheduler cuts.

Only a native parser may supply complete arguments. Here we recognize boundaries
and the narrow, irreversible prefix of a literal type/say operation.
"""

from dataclasses import dataclass
import re

from .literals import Literal, closing, literal


@dataclass(frozen=True, slots=True)
class Syntax:
    opens: tuple[str, ...]
    close: str
    call: re.Pattern
    parameter: re.Pattern
    end_parameter: str
    end_call: str
    control_open: bool

    def _string_argument(self, body):
        head = self.call.match(body)
        arg = head and self.parameter.match(body, head.end())
        if not arg or arg.groupdict().get("kind", "true") != "true":
            return None
        return head[1], arg[1], body[arg.end():]

    def _content(self, raw):
        return raw.removeprefix("\n").removesuffix("\n") if self.control_open else raw

    def string_prefix(self, body, name, field):
        """Append-only source up to the end of the first native string field."""
        arg = self._string_argument(body)
        if arg and arg[:2] == (name, field):
            raw = arg[2].partition(self.end_parameter)[0]
            return raw.removeprefix("\n") if self.control_open else raw
        return None

    def prefix(self, body: str, previous: Literal | None = None, *, preview=False) -> Literal | None:
        arg = self._string_argument(body)
        if not arg:
            return None
        name, field, raw = arg
        return literal(name, field, self._content(raw), closed=False, previous=previous, preview=preview)

    def stream_end(self, body: str) -> tuple[Literal, str] | None:
        """Append missing literal and model delimiters only when they agree."""
        arg = self._string_argument(body)
        if not arg:
            return None
        name, field, raw = arg
        end = self.end_parameter + self.end_call + self.close
        tag = re.search(r"<(?![\s0-9=])", raw)
        if tag:
            raw, markup = raw[:tag.start()], raw[tag.start():]
            if not end.startswith(markup):
                return None
            end = end[len(markup):]
        candidate = closing(name, field, raw, self._content, markup_started=bool(tag))
        if not candidate:
            return None
        value, suffix = candidate
        return value, suffix + end

    def fields(self, body: str) -> tuple[str, set[str]]:
        """Reject incomplete, repeated or ambiguous parameters before native conversion."""
        head = self.call.match(body)
        if not head or not body.endswith(self.end_call):
            raise ValueError("unrecognized tool envelope")
        fields = set()
        rest = body[head.end():-len(self.end_call)]
        while rest.strip():
            arg = self.parameter.match(rest)
            if not arg or arg[1] in fields:
                raise ValueError("ambiguous tool arguments")
            fields.add(arg[1])
            value, sep, rest = rest[arg.end():].partition(self.end_parameter)
            if not sep or self.parameter.search(value) or self.call.search(value):
                raise ValueError("unclosed tool parameter")
        return head[1], fields
