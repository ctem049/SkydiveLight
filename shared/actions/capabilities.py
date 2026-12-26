"""Action requirements shared by the compiler and the independent device validator."""
from dataclasses import dataclass

from .keys import check_holds


@dataclass(frozen=True, slots=True)
class InputCapabilities:
    timeline: bool
    key_holds: bool
    mouse_holds: bool
    timed_keys: bool
    type_paste: bool
    extra_keys: tuple[str, ...] = ()

    @classmethod
    def resolve(cls, options, *, timeline, extra_keys=None):
        """Intersect the endpoint's timeline flag with local input policy."""
        check_holds(options.timed_keys, options.input_ownership, options.key_holds, options.mouse_holds)
        timed = timeline and options.timed_keys and options.input_ownership
        # Explicit down/up can span turns even with timeline scheduling disabled.
        return cls(timed, options.key_holds, options.mouse_holds, options.timed_keys, options.type_paste,
                   getattr(options, "extra_keys", ()) if extra_keys is None else extra_keys)

    def require(self, motions):
        if not self.timeline:
            raise ValueError("timed input not negotiated")
        for motion in motions:
            if motion.kind not in ("down", "up"):
                continue
            if isinstance(motion.control, int):
                if not self.mouse_holds:
                    raise ValueError("mouse holds unavailable")
            elif not self.key_holds:
                raise ValueError("key holds unavailable")
