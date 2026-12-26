"""Local start decisions, independent of any window system. No grant is persisted."""
from dataclasses import dataclass
from enum import Enum, auto
from uuid import uuid4

from shared.events import Grant, Scope
from .preferences import ProfileSettings, SessionSelection


@dataclass(frozen=True, slots=True)
class Availability:
    mismatch: bool
    editable: bool
    start: bool
    incompatible: str | None = None


def availability(settings: ProfileSettings | None, expected_model, *, pending=False):
    if settings is None:
        return Availability(False, False, not pending)
    catalog = settings.catalog
    mismatch = bool(expected_model and catalog and catalog.defaults.model != expected_model)
    editable = bool(catalog and not mismatch and not pending)
    incompatible = settings.incompatible if editable else None
    return Availability(mismatch, editable, editable and not incompatible, incompatible)


class Pending(Enum):
    BLOCKED = auto()
    CHECK = auto()
    REFRESH = auto()


@dataclass(frozen=True, slots=True)
class Approved:
    grant: Grant
    selection: SessionSelection | None


@dataclass(frozen=True, slots=True)
class StartIntent:
    """Bind the click to its exact endpoint, settings, local features and device."""
    input: bool
    audio: bool
    overlay: bool
    microphone: bool
    display: bool
    context: tuple

    @staticmethod
    def _context(settings):
        return () if settings is None else (
            settings.endpoint, settings.catalog, settings.selected, settings.local, settings.microphone)

    @classmethod
    def capture(cls, settings, **choices):
        return cls(context=cls._context(settings), **choices)

    def current(self, settings):
        return self.context == self._context(settings)

    def approve(self, settings, expected_model, epoch, *, checked=None):
        """Call only on a local click or to finish that same click after preflight."""
        if not self.current(settings) or checked is not None and checked != self:
            return Pending.BLOCKED
        if not availability(settings, expected_model).start:
            return Pending.BLOCKED
        selection = None
        if settings is not None:
            if settings.unavailable(input=self.input, audio=self.audio, overlay=self.overlay):
                return Pending.BLOCKED
            if checked is None and settings.inspect and not settings.warm:
                return Pending.CHECK
            try:
                selection = settings.validate()
            except (OSError, ValueError, PermissionError):
                return Pending.REFRESH
        grant = Grant(Scope(uuid4().hex, epoch), video=True, input=self.input,
                      audio=self.microphone and self.audio, overlay=self.display and self.overlay)
        return Approved(grant, selection)
