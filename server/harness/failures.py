"""Classify remote failures without logging model text or trusting arbitrary messages."""

# IPC preserves the exception type and detail, not the resident traceback. Match
# only known literal parser errors. Unknown failures and reconciliation errors
# never authorize a fresh turn.
_FORMAT = {
    "tool not declared for this turn": "undeclared_tool",
    "unrecognized tool envelope": "tool_envelope",
    "ambiguous tool arguments": "tool_arguments",
    "unclosed tool parameter": "tool_parameter",
    "nested tool": "tool_nested",
    "reasoning inside tool": "tool_reasoning",
    "expected exactly one native tool call": "tool_parse",
    "native tool parse disagrees with envelope": "tool_fields",
}
_FATAL = {
    "published calls differ from final tool parse": "tool_review",
    "published tool identity changed": "tool_identity",
    "final native parse lost calls": "tool_review_missing",
    "prefix changed after publication": "stream_prefix",
    "invalid Unicode in model output": "output_encoding",
    "invalid slot layout": "frame_layout",
    "unconfirmed image reference on target rank": "vision_reference",
    "unexpected assistant prefix or image count": "template_shape",
}


def category(exc):
    if type(exc) is ValueError and len(exc.args) == 1 and type(exc.args[0]) is str:
        detail = exc.args[0]
        return _FORMAT.get(detail) or _FATAL.get(detail, "invalid_value")
    return "other"


def recoverable(kind, result, state):
    """A rejected suffix is local only when every published effect is accounted for."""
    if (kind not in _FORMAT.values() or result is None or result.reason != "error"
            or result.history is not None or not result.revisions
            or len(result.revisions) != len(state.inputs)
            or tuple(state.commits) != result.committed_calls
            or tuple(state.partial) != result.interrupted_calls):
        return False
    public = set(state.output)
    for fragment in (*state.commits.values(), *state.partial.values()):
        if fragment.request_id != result.request_id or state.source(fragment) is None:
            return False
        public.add(fragment.revision)
    applied = set()
    for index, row in enumerate(result.revisions):
        item = state.inputs.get(index)
        if (row.revision != index or item is None or not item.view
                or row.frame_seq != item.view.source.seq
                or (row.first_public_ns is not None) != (index in public)
                or row.progress.status not in ("applied", "not_applied", "committed_no_output")):
            return False
        if row.progress.status == "applied":
            applied.add(index)
    return bool(applied) and public <= applied


def recovery_note(result, wait):
    """Only the invalid suffix is discarded. CLI tickets do not prove physical execution."""
    lines = ["Invalid tool call. The malformed remainder was discarded."]
    if result.committed_calls:
        lines.append("Earlier tool calls are recorded. Check their results and device status. "
                     "Do not repeat submitted actions, including those still in progress.")
    if result.interrupted_calls:
        lines.append("A stream was interrupted. A prefix may have been delivered. "
                     "Do not repeat it or any already closed actions. Check the new observation before continuing.")
    if not result.committed_calls and not result.interrupted_calls:
        lines.append("No tool action was sent for that turn.")
    lines.append("Use the new screen and latest user request.")
    if wait:
        lines.append(f"Use {wait} if idle.")
    return " ".join(lines)
