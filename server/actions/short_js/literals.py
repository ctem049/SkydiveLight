"""Literal calls and one fixed timing block. No JS engine or expression evaluation."""

import json
import re

MAX_BYTES = 65536
MAX_CALLS = 48
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)", re.ASCII)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate argument")
        obj[key] = value
    return obj


class Reader:
    """Read unqualified calls and reject executable expressions."""

    def __init__(self, source):
        if type(source) is not str or len(source.encode()) > MAX_BYTES:
            raise ValueError("invalid program")
        self.source = source
        self.i = 0
        self.count = 0

    def spaces(self):
        while self.i < len(self.source) and self.source[self.i] in " \n\r\t":
            self.i += 1

    def take(self, token):
        self.spaces()
        if self.source.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def need(self, token):
        if not self.take(token):
            raise ValueError(f"expected {token} at {self.i}")

    def name(self):
        self.spaces()
        match = _IDENTIFIER.match(self.source, self.i)
        if not match:
            raise ValueError(f"expected identifier at {self.i}")
        self.i = match.end()
        return match[0]

    def string(self):
        quote = self.source[self.i]
        self.i += 1
        pieces = ['"']
        while self.i < len(self.source):
            ch = self.source[self.i]
            self.i += 1
            if ch == quote:
                pieces.append('"')
                value = json.loads("".join(pieces))
                value.encode()  # no incomplete surrogate
                return value
            if ch == "\\":
                if self.i == len(self.source):
                    break
                ch = self.source[self.i]
                self.i += 1
                if ch != "'":
                    pieces.append("\\")
            elif ch == '"':
                pieces.append("\\")
            pieces.append(ch)
        raise ValueError("unfinished string")

    def items(self, end, depth=0, *, obj=False):
        entries = []
        while not self.take(end):
            if len(entries) >= 128 or depth > 6:
                raise ValueError("literal limit")
            if obj:
                key = (
                    self.string() if self.source[self.i : self.i + 1] in ("'", '"') else self.name()
                )
                self.need(":")
            value = self.value(depth)
            entries.append((key, value) if obj else value)
            if not self.take(","):
                self.need(end)
                break
        return unique(entries) if obj else entries

    def value(self, depth):
        self.spaces()
        if self.source[self.i : self.i + 1] in ("'", '"'):
            return self.string()
        if self.take("["):
            return self.items("]", depth + 1)
        if self.take("{"):
            return self.items("}", depth + 1, obj=True)
        for token, value in (("true", True), ("false", False), ("null", None)):
            if self.take(token):
                return value
        match = _NUMBER.match(self.source, self.i)
        if match and len(match[0]) <= 10:
            self.i = match.end()
            return int(match[0])
        raise ValueError(f"expected literal at {self.i}")

    def separator(self, block=False):
        end = self.i
        if (not self.take(";") and self.i < len(self.source)
                and not (block and self.source[self.i] == "}")
                and "\n" not in self.source[end:self.i]):
            raise ValueError("missing statement boundary")
        self.spaces()

    def calls(self, *, block=False, after=0):
        out = []
        if after:
            self.i = after
            self.separator()
            if self.i == len(self.source):
                return out
        self.spaces()
        while self.i < len(self.source) and not (block and self.source[self.i] == "}"):
            method = self.name()
            self.need("(")
            if method == "group":
                if block:
                    raise ValueError("nested group")
                for token in ("(", ")", "=>", "{"):
                    self.need(token)
                args = self.calls(block=True)
                self.need("}")
                self.need(")")
            else:
                self.count += 1
                if self.count > MAX_CALLS:
                    raise ValueError("too many calls")
                args = self.items(")")
            out.append((method, args))
            self.separator(block)
        if not out:
            raise ValueError("empty program")
        return out
