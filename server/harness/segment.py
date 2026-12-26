"""Task markers close one CLI segment. Authorization belongs to the live link."""

from dataclasses import dataclass
import re

from shared.events.overlay import CAPTION_LIMIT


_MARKERS = ("[TASK=DONE]", "[TASK=FAIL]", "[TASK=INFEASIBLE]")
_END = re.compile(r"(?:^|\n)\s*\[TASK=(DONE|FAIL|INFEASIBLE)\]\s*$")
_BAD_TAG = re.compile(r"<(?:/?(?:think|thinking|analysis|reasoning|tool_call|function|exec)\b|\|)", re.I)
FOLLOWUP = ("The previous task ended. Continue observing and listening. "
            "Do not replay previous actions. Stay on standby until instructed. "
            "Follow the latest user instructions and the current video.")


@dataclass(frozen=True, slots=True)
class TaskEnd:
    request_id: str
    marker: str
    text: str

    @property
    def status(self):
        return "DONE" if self.marker == "DONE" else "FAIL"


def final_text(result, output):
    """Only a clean, applied final revision may count as a text-only response."""
    if (not result or result.reason != "stop" or result.committed_calls
            or result.interrupted_calls or not result.revisions):
        return None
    # A marker from before a mid-decode intervention cannot end the new task.
    revision = next((r for r in reversed(result.revisions)
                     if r.progress.status != "not_applied"), None)
    if revision is None or revision.progress.status != "applied":
        return None
    return "".join(output.get(revision.revision, ()))


def task_end(result, output):
    text = final_text(result, output)
    if not text:
        return None
    if match := _END.search(text):
        return TaskEnd(result.request_id, match[1], text)
    return None


def public_caption(text, limit=CAPTION_LIMIT):
    """Avoid displaying the terminal line, including prefixes split across content events."""
    if _BAD_TAG.search(text):
        return ""
    text = _END.sub("", text)
    before, _, line = text.rpartition("\n")
    if any(marker.startswith(line.strip()) for marker in _MARKERS):
        text = before
    text = "".join(c for c in " ".join(text.split()) if c.isprintable())
    return text if len(text) <= limit else text[:limit - 1] + "…"
