"""One local UI owner. The renderer supplies hooks, never a second grant or worker."""
from dataclasses import replace
from client.defaults import PERSISTENT_MARKS

from ._session import Phase, SessionView
from .approval import Pending, StartIntent


class SessionController:
    """Serialize local clicks, asynchronous rechecks and launch on the UI thread."""

    def __init__(self, start, settings=None, *, persistent_marks=PERSISTENT_MARKS, view_factory=SessionView):
        self.start = start
        self.view_factory = view_factory
        self.settings = settings
        self.persistent_marks = persistent_marks
        self.pending = None
        self.active = None
        self.epoch = 0
        self.closed = False

    def cancel(self):
        self.pending = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel()
        if self.active:
            self.active.stop()
        if self.settings:
            self.settings.cancel_probe()

    def _view(self, decision):
        view = self.view_factory(decision.grant, selection=decision.selection,
                                 persistent_marks=self.persistent_marks)
        if decision.selection:
            view.update(hz=decision.selection.selected.hz)
        return view

    def authorize(self, request: StartIntent, expected_model, *, checked=None,
                  prepare, show, attach=None):
        """Prepare mandatory privacy UI before launching. Only an optional layer may downgrade.

        Pass back the exact pending object on a completed probe. A stale or replayed probe
        cannot approve a different click. All hooks run before the worker can access devices.
        """
        if self.closed or self.active is not None or self.pending is not checked:
            return Pending.BLOCKED
        self.cancel()
        decision = request.approve(self.settings, expected_model, self.epoch + 1,
                                   checked=checked)
        if isinstance(decision, Pending):
            if decision is Pending.CHECK:
                self.pending = request
            if decision is Pending.REFRESH or decision is Pending.CHECK and not self.settings.pending:
                self.settings.refresh()
            return decision

        self.epoch += 1
        self.active = self._view(decision)
        downgraded = False
        try:
            prepare(self.active)
            if self.closed:
                raise PermissionError("closed during preparation")
            if decision.grant.overlay:
                try:
                    if attach is None:
                        raise RuntimeError("no overlay available")
                    attach(self.active)
                except Exception:
                    self.active.stop()
                    decision = replace(decision, grant=replace(decision.grant, overlay=False))
                    self.active = self._view(decision)
                    downgraded = True
            show(self.active, downgraded)
            if self.closed:
                raise PermissionError("closed during launch")
            self.active.launch(self.start, loop=self.settings.loop if self.settings else None)
        except BaseException:
            self.active.stop()
            self.active = None
            raise

        return self.active

    def retire(self, view):
        """Detach the displayed handle only after the host has observed worker completion."""
        if view is not None and view is self.active:
            if view.snapshot().phase not in (Phase.READY, Phase.CLOSED):
                raise RuntimeError("worker still active")
            self.active = None
