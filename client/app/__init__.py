"""Local UI. Only the user can start a grant or resume local input."""

from typing import Protocol

from shared.events import Grant, Overlay
from shared.protocol.preferences import DEFAULT_LANGUAGE
from client import defaults
from client.input.contract import DEFAULT_INPUT

from ._session import SessionView, Start, callbacks_for, desktop_worker
from ._status import ControlHints, session_summary


__all__ = ["ControlHints", "session_summary", "SessionView", "Start", "View", "callbacks_for", "run_panel", "desktop_worker"]


def run_panel(start: Start, *, target_name: str, peer_name: str,
              microphone_name: str | None = None, language: str = DEFAULT_LANGUAGE,
              allow_overlay: bool | None = None, overlay_target=None,
              persistent_marks: bool = defaults.PERSISTENT_MARKS, settings=None, expected_model=None, direct_audio=None, direct_game=DEFAULT_INPUT.game_mode) -> None:
    """Open the Windows permission panel. Each user click calls await start(grant, view)."""
    from .windows._panel import run
    run(start, target_name, peer_name, microphone_name, language,
        allow_overlay=allow_overlay, overlay_target=overlay_target,
        persistent_marks=persistent_marks, settings=settings, expected_model=expected_model,
        direct_audio=direct_audio, direct_game=direct_game)


class View(Protocol):
    """Optional async authorization API for embedders. GUI launchers accept Start instead."""
    async def authorize(self) -> Grant | None:
        """Ask locally before capture. None means do nothing."""
        ...

    def show(self, event: Overlay) -> None: ...
    def clear(self) -> None: ...
