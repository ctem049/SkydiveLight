"""Aggregate evidence from the engine and the public consumer separately."""

from dataclasses import dataclass
from time import monotonic_ns

from ..api import Finished, Progress, Revision, ToolFragment
from .backend import Pending


@dataclass(slots=True)
class _Row:
    pending: Pending
    offered_ns: int
    generated: int = 0
    public_ns: int | None = None
    vision: tuple = ()


class Accounting:
    def __init__(self, request_id, frame_seq, options):
        self.request_id = request_id
        self.options = options.sampling
        self.speculation = None
        self.rows = [_Row(Pending(0, frame_seq), monotonic_ns())]
        self.committed = []
        self.published = []
        self.interrupted = []
        self.open_calls = set()
        self.context_tokens = 0
        self.cached = None
        self.started = False

    def offer(self, pending, offered_ns=None):
        row = _Row(pending, monotonic_ns() if offered_ns is None else offered_ns)
        self.rows.append(row)
        return row.offered_ns

    def sample(self, part, revision, now):
        if part.finish_reason and part.next_revision is None:
            self.speculation = part.speculation
        row = self.rows[revision]
        if revision == 0 and not row.generated and part.token_ids:
            row.pending.progress = Progress("applied", applied_ns=now)
        elif revision == 0 and not row.generated and part.next_revision == 1:
            # The backend explicitly committed a continuation of the original
            # prompt. There was no independent decode from revision zero.
            row.pending.progress = Progress("committed_no_output", boundary_ns=now)
        row.generated += len(part.token_ids)
        if part.vision:
            row.vision = part.vision
        if part.input_tokens is not None:
            self.started = True
            self.context_tokens += part.input_tokens
        if part.cached_tokens is not None and self.cached is None:
            self.cached = part.cached_tokens
        self.context_tokens += len(part.token_ids)

    def publish(self, event):
        row = self.rows[event.revision]
        if row.public_ns is None:
            row.public_ns = monotonic_ns()
        if isinstance(event, ToolFragment):
            if event.phase == "delta":
                self.open_calls.add(event.call_id)
            else:
                self.open_calls.discard(event.call_id)
                self.published.append(event)
                ids = self.committed if event.phase == "commit" else self.interrupted
                ids.append(event.call_id)

    def finish(self, reason, history):
        revisions = []
        for row in self.rows:
            pending = row.pending
            progress = pending.progress
            if progress.status == "queued":
                progress = Progress("cancelled" if reason == "cancelled" else "unconfirmed")
            revisions.append(Revision(pending.revision, pending.frame_seq, row.offered_ns,
                                      progress, row.generated, row.public_ns, row.vision))
        return Finished(
            self.request_id, reason, tuple(revisions), tuple(self.committed),
            (*self.interrupted, *sorted(self.open_calls)),
            self.context_tokens if self.started else None, self.cached, history, monotonic_ns(),
            self.options, self.speculation,
        )
