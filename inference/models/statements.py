"""Find candidate boundaries only. The Harness parses and authorizes each call."""
import re

STATEMENT_ARGUMENT = ("js", "code")
_STANDALONE = re.compile(r"\s*(?:release(?:All)?|wait(?:_for_observation)?)\s*\(")


class Boundaries:
    """Scan accepted characters once, including escapes spanning decode batches."""

    name, field = STATEMENT_ARGUMENT

    def verify(self, name, args, prefix):
        """The native parser must agree with every already published character."""
        source = args.get(self.field)
        if (name != self.name or len(args) != 1 or type(source) is not str
                or not source.startswith(prefix)):
            raise ValueError("prefix changed after publication")
        return source

    def __init__(self):
        self.position = self.depth = self.count = 0
        self.quote = ""
        self.escape = self.stopped = False

    def closed(self, code):
        if self.stopped or code is None:
            return
        for i in range(self.position, len(code)):
            ch = code[i]
            self.position = i + 1
            if self.quote:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == self.quote:
                    self.quote = ""
            elif ch in ("'", '"'):
                self.quote = ch
            elif ch == "(":
                self.depth += 1
            elif ch == ")":
                self.depth -= 1
                if self.depth == 0:
                    self.count += 1
                    if self.count > 48 or _STANDALONE.match(code):
                        self.stopped = True
                        return
                    yield code[:self.position]
            elif ch == "<":
                self.stopped = True
                return
            if self.position >= 65536 or self.depth < 0:
                self.stopped = True
                return
