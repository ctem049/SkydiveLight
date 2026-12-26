"""Check the published decisions against a fresh parse of the accepted output.

vLLM may invent new call IDs on each parse. Identity on this wire is the logical
request and ordinal, including ordinals consumed by interrupted text streams.
"""

import json


def _canonical(name, arguments):
    return name, json.dumps(arguments, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _public_calls(reader, ids):
    """Decode a whole revision independently of the streaming envelope scanner."""
    fmt = reader.syntax
    if ids and ids[-1] == reader.eos:
        ids = ids[:-1]
    # Only a real reasoning end makes tool examples public. Handle later private spans too.
    thinking = True
    public = []
    for token in ids:
        if token == reader.begin:
            thinking = True
        elif token == reader.end:
            thinking = False
        elif not thinking:
            public.append(token)
    if fmt.control_open and not any(t in reader.opens for t in public):
        return ""
    text = reader.tokenizer.decode(public, skip_special_tokens=False)
    if not any(mark in text for mark in fmt.opens):
        return ""
    # Never turn a cut literal or discarded parameter into an executable call.
    # DSML may have complete invocations before an interrupted one in the same group.
    last = max(text.rfind(mark) for mark in fmt.opens)
    if text.rfind(fmt.close) < last:
        end = text.rfind(fmt.end_call, last)
        if fmt.control_open or end < 0:
            text = text[:last]
        else:
            text = text[:end + len(fmt.end_call)] + fmt.close
    return text if any(mark in text for mark in fmt.opens) else ""


class FinalReview:
    """Retain only this turn's sampled IDs, never the prompt or injected syntax."""

    def __init__(self, parse_all):
        self.parse_all = parse_all
        self.segments = {}

    def accept(self, batch):
        key = (batch.revision, batch.frame_seq)
        self.segments.setdefault(key, []).extend(batch.token_ids)

    def verify(self, request, reader, published):
        expected = []
        for ordinal, event in enumerate(published):
            if event.request_id != request or event.call_id != f"{request}/{ordinal}":
                raise ValueError("published tool identity changed")
            if event.phase == "commit":
                expected.append(((event.revision, event.frame_seq),
                                 _canonical(event.name, json.loads(event.arguments_json))))
        actual = []
        for key, ids in self.segments.items():
            text = _public_calls(reader, ids)
            if text:
                actual.extend((key, _canonical(name, args)) for name, args in self.parse_all(text))
        if actual != expected:
            raise ValueError("published calls differ from final tool parse")
