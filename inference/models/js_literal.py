"""Incremental text inside a single js(code) call. Never evaluate a program."""
import json
import re

_HEAD = re.compile(r"""\s*(type|say)\s*\(\s*(['"])""")
_ESCAPE = re.compile(r"""\\(?:["'\\/bfnrt]|u[0-9a-fA-F]{4})""")
_UNICODE = re.compile(r"\\u[0-9a-fA-F]{0,3}$")


def literal_prefix(source, *, closed=False, preview=False):
    """Return (kind, decoded, missing syntax). Incomplete escapes are never guessed."""
    head = _HEAD.match(source)
    if not head or len(source) > 65536:
        return None
    kind, quote = head.groups()
    i = head.end()
    text = []
    missing = quote + ")"
    # Fast path for long unescaped dictation. Still check the consuming envelope.
    if not closed and source.find(quote, i) == -1 and source.find("\\", i) == -1:
        value = source[i:]
        if (0 < len(value) <= (2048 if kind == "say" else 32768)
                and value.isprintable() and "｜DSML｜" not in value and "\ufffd" not in value):
            return kind, value, missing
        return None
    while i < len(source):
        ch = source[i]
        if ch == quote:
            suffix = source[i+1:].strip()
            if not suffix:
                missing = ")"
            elif re.fullmatch(r"\)\s*;?", suffix):
                missing = ""
            elif closed and re.match(r"\)[ \t]*(?:;|\n)", source[i+1:].lstrip(" \t")):
                # Report the first literal only. The Harness checks the full program
                # before admitting any following calls, with no prefix replay.
                missing = ""
            else:
                return None
            break
        if ch == "\\":
            esc = _ESCAPE.match(source, i)
            if not esc:
                if preview and (i+1 == len(source) or _UNICODE.fullmatch(source[i:])):
                    break
                return None
            raw = esc[0]
            i = esc.end()
            if raw == "\\'":
                text.append("'")
                continue
            unit = json.loads('"' + raw + '"')
            if 0xD800 <= ord(unit) <= 0xDBFF:
                other = _ESCAPE.match(source, i)
                if not other or not other[0].startswith("\\u"):
                    if preview and (i == len(source) or _UNICODE.fullmatch(source[i:]) or source[i:] == "\\"):
                        break
                    return None
                unit = json.loads('"' + raw + other[0] + '"')
                i = other.end()
            if any(0xD800 <= ord(c) <= 0xDFFF for c in unit):
                return None
            text.append(unit)
            continue
        if ord(ch) < 32 or ch == "\ufffd" or 0xD800 <= ord(ch) <= 0xDFFF:
            return None
        text.append(ch)
        i += 1
    if closed and missing:
        return None
    value = "".join(text)
    if (not value or len(value) > (2048 if kind == "say" else 32768)
            or "｜DSML｜" in value or "\ufffd" in value
            or any(not c.isprintable() and c not in "\t\n" for c in value)):
        return None
    return kind, value, missing
