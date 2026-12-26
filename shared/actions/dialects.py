"""Action languages on the wire. No parser or platform dependency."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Dialect:
    name: str
    supports_timeline: bool

    def check_timing(self, enabled: bool) -> None:
        if type(enabled) is not bool or enabled and not self.supports_timeline:
            raise ValueError("timeline and action protocol disagree")


SHORT_JS = Dialect("short_js", True)
DIALECTS = MappingProxyType({SHORT_JS.name: SHORT_JS})


def dialect(name: str) -> Dialect:
    if type(name) is not str or name not in DIALECTS:
        raise ValueError("unsupported action protocol")
    return DIALECTS[name]
