"""Versioned model feedback. Acknowledgement refers to an offered observation."""
from dataclasses import dataclass

from ..observation import View
from .ledger import Call


@dataclass
class Outcome:
    number: int
    label: str
    end: int | None
    completed: bool
    offered: int | None = None


class ActionFeedback:
    def __init__(self, recent_limit: int, show_progress: bool):
        if type(recent_limit) is not int or recent_limit < 1:
            raise ValueError("recent_limit must be a positive integer")
        self.recent_limit = recent_limit
        self.show_progress = show_progress
        self.version = self.seen = 0
        self.notes: list[Outcome] = []
        self.resume_pending = False
        self.resume_version = None
        self.visible_marks = 0
        self.removal_version = 0

    def annotations(self, event):
        if event.disappeared:
            # Retain the transition until a model observation containing it is adopted.
            self.version += 1
            self.removal_version = self.version
        self.visible_marks = event.visible

    def handoff(self, pending: bool):
        self.resume_pending = pending
        self.resume_version = None

    def unsent(self, number, source, reason):
        self.notes.append(Outcome(number, f"{source} not sent ({reason})", None, False))
        self._trim()

    def report(self, call: Call):
        if call.closed and not call.pending and call.results:
            complete = call.results == {"completed"} and not call.failed
            status = "/".join(sorted(call.results))
            if call.has_typing and not complete:
                detail = "incomplete sequence including type" if call.operation == "sequence" else "incomplete type"
                status = f"{detail}. Do not repeat the prefix. {status}"
            if call.details:
                status += " (" + ", ".join(call.details) + ")"
            self.note(call, status, None if call.unknown_time else call.ended_ns, complete)
            call.results.clear()

    def note(self, call, status, end, completed=False):
        label = f"{call.label} {status}"
        self.notes.append(Outcome(call.number, label, end, completed))
        self._trim()

    def acknowledge(self, version: int):
        self.seen = max(self.seen, min(version, self.version))
        if self.resume_version is not None and self.seen >= self.resume_version:
            self.resume_pending = False
            self.resume_version = None
        self._trim()

    def _trim(self):
        if len(self.notes) > self.recent_limit:
            # An older, slow result must not displace a newer call. Keep all
            # unconsumed outcomes even when they exceed the recent-history limit.
            self.notes.sort(key=lambda n: n.number)
            past = self.notes[:-self.recent_limit]
            self.notes = [n for n in past if n.offered is None or n.offered > self.seen] + (
                self.notes[-self.recent_limit:])

    def render(self, frame: View, *, pending, calls, held, blocked) -> str:
        # A logical typing call may have many receipts. Never show character progress.
        ongoing = {c.number: c for c in pending.values()}
        ongoing.update((c.number, c) for c in calls.values()
                       if c.operation == "type" and not c.closed)
        lines = []
        if self.removal_version > self.seen:
            lines.append("Earlier annotations disappeared." if self.visible_marks
                         else "All annotations disappeared. None remain visible.")
        if self.visible_marks:
            lines.append(f"Annotations still visible to the user: {self.visible_marks}. "
                         "They are not part of the video.")
        caution = False
        rows = []
        for number, call in ongoing.items():
            if not self.show_progress and not call.interrupted_by:
                continue
            status = call.stage
            if call.started_ns is not None:
                age = (frame.source.captured_ns - call.started_ns) / 1e6
                if age < 0:
                    status += f" (worker started {-age:.1f} ms after capture, effect not visible in this image)"
                else:
                    status += f" (worker started {age:.1f} ms before capture, completion unconfirmed)"
            elif call.queued_ns is not None:
                age = (frame.source.captured_ns - call.queued_ns) / 1e6
                when = "before" if age >= 0 else "after"
                status += f" ({abs(age):.1f} ms {when} capture, not yet confirmed started)"
            elif call.stage == "dispatching":
                status += " (device receipt pending)"
            elif call.summary:
                status += " (awaiting dispatch)"
            if call.interrupted_by:
                status = f"unknown ({call.interrupted_by} during prior input, awaiting device receipt)"
                caution = True
            rows.append((number, f"{call.label} {status}"))
        if blocked:
            lines.append(f"Observe only: {blocked}. Do not issue or queue input.")
        elif self.resume_pending:
            lines.append("User control ended. Use this fresh frame. Never replay cancelled input.")
            if self.resume_version is None:
                self.version += 1
                self.resume_version = self.version
        for (kind, value), (down, _) in held.items():
            if down is not False:
                state = "dispatched down" if down else "state unknown"
                lines.append(f"{kind} {value} {state}")
        completed = False
        for note in self.notes:
            label = note.label
            if note.end is not None:
                delta = frame.source.captured_ns - note.end
                direction = "before" if delta >= 0 else "after"
                label += f" ({abs(delta)/1e6:.1f} ms {direction} capture)"
            if note.offered is None and (not note.completed or note.end is None
                                         or frame.source.captured_ns >= note.end):
                self.version += 1
                note.offered = self.version
            if note.completed and not self.show_progress:
                continue
            completed |= note.completed
            caution |= not note.completed
            rows.append((note.number, label))
        # A later queued step must not obscure an earlier completion in the same js.
        rows.sort(key=lambda row: row[0])
        lines.extend(f"#{number} {label}" for number, label in rows)
        if completed:
            lines.append("Input execution only. The UI may still be updating.")
        if caution:
            lines.append("Check the current state. Do not repeat uncertain or partial input.")
        return "\n".join(lines)
