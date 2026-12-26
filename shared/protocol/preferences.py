"""Settings are values, never authority. Only the selected deployment sets the limits."""
from dataclasses import dataclass, field, fields
from math import isfinite
import re

DEFAULT_LANGUAGE = "en"
LANGUAGES = (DEFAULT_LANGUAGE, "zh")
# Menu suggestions do not limit valid overrides.
DEFAULT_BUDGETS = (1, 64, 128, 256, 512, 1024)
SCALES = ("auto", "fixed", "1/1", "3/4", "2/3", "1/2", "1/3", "1/4")

@dataclass(frozen=True, slots=True)
class ModelProfile:
    label: str


PROFILES = {"QWEN": ModelProfile("Qwen4"), "DEEPSEEK": ModelProfile("DeepSeek")}
MODELS = tuple(PROFILES)


def valid_model_id(value):
    """Safe for local preference keys. Registration and pinning remain separate."""
    return (type(value) is str and re.fullmatch(r"[A-Z][A-Z0-9_]{0,47}", value) is not None
            and not re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", value))


def model_label(model_id):
    if not valid_model_id(model_id):
        raise ValueError("invalid desktop model identity")
    return PROFILES[model_id].label if model_id in PROFILES else model_id


@dataclass(frozen=True, slots=True)
class Preferences:
    model: str
    language: str
    hz: float
    early: bool
    scale: str
    thinking: int
    stream_type: bool = True
    show_progress: bool = True
    early_voice: bool = True
    reset_on_frame: bool = False
    compaction: int | None = field(default=None, metadata={"omit_default": True})
    # None follows the negotiated conversation language.
    asr_language: str | None = field(default=None, metadata={"omit_default": True})
    continuous_task: bool = field(default=False, metadata={"omit_default": True})

    def __post_init__(self):
        if (not valid_model_id(self.model) or self.language not in LANGUAGES
                or self.asr_language is not None and self.asr_language not in LANGUAGES
                or type(self.hz) is not float or not isfinite(self.hz) or self.hz <= 0
                or any(type(flag) is not bool for flag in (
                    self.early, self.stream_type, self.show_progress, self.early_voice, self.reset_on_frame,
                    self.continuous_task))
                or self.scale not in SCALES
                or self.compaction is not None and (type(self.compaction) is not int or self.compaction <= 0)
                or type(self.thinking) is not int or self.thinking < 1):
            raise ValueError("invalid desktop preferences")


DESKTOP_EDITS = frozenset({"language", "asr_language", "scale", "thinking", "compaction"})
EDITABLE = tuple(f.name for f in fields(Preferences) if f.name not in ("model", "hz"))


@dataclass(frozen=True, slots=True)
class Catalog:
    defaults: Preferences
    editable: tuple[str, ...]
    max_thinking: int
    audio: bool
    input: bool
    overlay: bool
    # First value is the deployed trigger. None in a preference follows it across deployments.
    thresholds: tuple[int, ...] = field(default=(), kw_only=True, metadata={"omit_default": True})
    suggested_thinking: tuple[int, ...] = field(default=(), kw_only=True, metadata={"omit_default": True})

    def __post_init__(self):
        if (not isinstance(self.defaults, Preferences)
                or type(self.editable) is not tuple or not set(self.editable) <= set(EDITABLE)
                or self.defaults.compaction is not None or self.defaults.asr_language is not None
                or type(self.thresholds) is not tuple or len(self.thresholds) > 64
                or any(type(n) is not int or n <= 0 for n in self.thresholds)
                or len(set(self.thresholds)) != len(self.thresholds)
                or bool(self.thresholds) != ("compaction" in self.editable)
                or type(self.max_thinking) is not int
                or self.max_thinking < self.defaults.thinking
                or any(type(v) is not bool for v in (self.audio, self.input, self.overlay))):
            raise ValueError("invalid deployment limits")

        values = self.suggested_thinking
        if (type(values) is not tuple or len(values) > 64
                or any(type(n) is not int or not 0 < n <= self.max_thinking for n in values)
                or len(set(values)) != len(values)):
            raise ValueError("invalid thinking suggestions")

    def thinking_choices(self, current: Preferences):
        """Include a valid saved budget even when it is absent from server hints."""
        hints = self.suggested_thinking or DEFAULT_BUDGETS
        values = {*hints, self.defaults.thinking, current.thinking, self.max_thinking}
        return tuple(sorted(n for n in values if 0 < n <= self.max_thinking))

    def check(self, value):
        if (not isinstance(value, Preferences) or value.model != self.defaults.model
                or value.hz != self.defaults.hz or value.thinking > self.max_thinking
                or value.compaction is not None and value.compaction not in self.thresholds
                or any(getattr(value, k) != getattr(self.defaults, k)
                       for k in EDITABLE if k not in self.editable)):
            raise PermissionError("preferences differ from deployment policy")
        return value
