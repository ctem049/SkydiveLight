"""Size and timing bounds shared by desktop tool adapters."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_chars: int = 65536
    type_delay_ms: int = 2
    max_type_delay_ms: int = 100
    max_text_bytes: int = 100000

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (
                self.max_chars,
                self.max_type_delay_ms, self.max_text_bytes)):
            raise ValueError("expected positive integer limits")
        if type(self.type_delay_ms) is not int or not 0 <= self.type_delay_ms <= self.max_type_delay_ms:
            raise ValueError("invalid default typing delay")
