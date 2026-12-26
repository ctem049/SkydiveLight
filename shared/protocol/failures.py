"""Closed, content-free setup failures. No device identifiers or remote error text."""
from enum import StrEnum


class Rejection(StrEnum):
    DENIED = "denied"
    PROFILE = "profile"
    PLATFORM = "platform"
    ACTIONS = "actions"
    AUDIO = "audio"
    SETTINGS = "settings"
    GEOMETRY = "geometry"
    CODEC = "codec"
    STALE = "stale"
    BUSY = "busy"
    UNAVAILABLE = "unavailable"


class HandshakeRejected(PermissionError):
    def __init__(self, reason: Rejection):
        self.reason = Rejection(reason)
        super().__init__(f"desktop.{self.reason.value}")


class SetupTimeout(TimeoutError):
    def __init__(self, phase):
        if phase not in {"control", "gather", "answer", "media", "confirm", "opening"}:
            raise ValueError("invalid setup phase")
        self.tag = "setup.timeout." + phase
        super().__init__(self.tag)


class StartupStopped(PermissionError):
    def __init__(self, *, failed=False, paused=False):
        self.tag = "setup.controls" if failed else "setup.paused" if paused else "setup.stopped"
        super().__init__(self.tag)


def error_tag(exc):
    if isinstance(exc, (SetupTimeout, StartupStopped)):
        return exc.tag
    return ("desktop." + exc.reason.value if isinstance(exc, HandshakeRejected)
            else type(exc).__name__)


class MediaBackpressure(BufferError):
    """A sample was definitely NOT submitted. Its capture identity is still consumed."""
