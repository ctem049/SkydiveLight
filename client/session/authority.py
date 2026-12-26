"""Local controls own authority. A network peer may stop, never resume, input."""
from dataclasses import dataclass, replace
from typing import Callable

from shared.events import Control, Grant


@dataclass(slots=True)
class LocalAuthority:
    """All transitions run synchronously under the session lock."""
    grant: Grant
    clock: Callable[[], int]
    generation: int = 0
    stamp: int = -1
    paused: bool = False
    manual: bool = False
    revoked: bool = False

    def _tick(self):
        self.stamp = max(self.stamp + 1, self.clock())
        return self.stamp

    def local(self, kind, *, opening, blocked, advance) -> Control | None:
        if kind not in ("manual", "handoff", "pause", "resume", "cancel", "revoke"):
            raise ValueError("unrecognized local event")
        if self.revoked:
            return None
        if kind == "pause" and opening:
            kind = "revoke"
        if kind == "resume" and (not self.paused or blocked):
            return None
        manual_change = kind in ("manual", "handoff")
        if manual_change and (kind == "manual") == self.manual:
            return None
        stamp = self._tick()
        period = None
        if kind in ("pause", "resume", "cancel") and self.grant.audio:
            period = advance(stamp)
        return self._accept(Control(self.grant.scope, self.generation + int(not manual_change),
                                    kind, stamp, period))

    def remote(self, event: Control) -> Control | None:
        if self.revoked or event.scope != self.grant.scope:
            return None
        if event.kind == "revoke":
            return event  # The session ends via its local revoke path.
        if (event.kind in ("pause", "cancel") and type(event.generation) is int
                and event.generation > self.generation):
            # Remote time cannot define the local capture boundary.
            return self._accept(replace(event, changed_ns=self._tick()))
        return None

    def _accept(self, event):
        self.generation = event.generation
        if event.kind in ("manual", "handoff"):
            self.manual = event.kind == "manual"
        elif event.kind in ("pause", "resume"):
            self.paused = event.kind == "pause"
        elif event.kind == "revoke":
            self.revoked = True
        return event
