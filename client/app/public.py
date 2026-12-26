"""Settings exposed in the compact Desktop Client."""

from shared.protocol.preferences import DESKTOP_EDITS

VISIBLE = DESKTOP_EDITS | {"microphone", "game_mode"}
