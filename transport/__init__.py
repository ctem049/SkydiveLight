"""Optional WebRTC deployment. Importing this module never opens a socket or DLL."""

from ._native import RtcConfig
from .signaling import Connection, Listener, connect, inspect_service, listen

__all__ = ["Connection", "Listener", "RtcConfig", "connect", "inspect_service", "listen"]
