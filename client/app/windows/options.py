"""Windows-only preferences. No UI imports or hardware initialization."""
from dataclasses import dataclass

from client.defaults import KEY_MAPPING, RECORD_OVERLAY
from client.platform.windows import KEY_MAPPINGS
from ..preferences import LocalOptions


@dataclass(frozen=True, slots=True)
class WindowsOptions(LocalOptions):
    mapping: str = KEY_MAPPING
    record_overlay: bool = RECORD_OVERLAY

    def __post_init__(self):
        LocalOptions.__post_init__(self)
        if self.mapping not in KEY_MAPPINGS or type(self.record_overlay) is not bool:
            raise ValueError("invalid local settings")
