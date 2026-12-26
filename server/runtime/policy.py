"""Server defaults, editable ranges and checked overrides. No sockets or deployment identities."""
from dataclasses import dataclass, replace

from shared.protocol.desktop import DesktopCatalog
from shared.protocol.preferences import DEFAULT_BUDGETS, Preferences

from ..actions.catalog import supports_typing


@dataclass(frozen=True, slots=True)
class ModelPolicy:
    paired_voice: bool


PROFILES = {"QWEN": ModelPolicy(paired_voice=True), "DEEPSEEK": ModelPolicy(paired_voice=False)}


def _thinking_choices(policy, maximum, current):
    """Limit menu hints to the thinking budget accepted by the engine."""
    values = policy.get("suggested_thinking", list(DEFAULT_BUDGETS))
    if (type(values) is not list or not 1 <= len(values) <= 64
            or any(type(n) is not int or n <= 0 for n in values)):
        raise ValueError("invalid suggested_thinking list")
    return tuple(sorted({n for n in values if n <= maximum})) or (current,)


def memory_thresholds(memory, policy):
    if memory is None or "compaction" not in policy.get("editable", ()):
        return ()
    choices = policy.get("compaction_thresholds", [])
    if not isinstance(choices, list):
        raise ValueError("expected compaction_thresholds in tokens")
    # Validate configured overrides before opening a connection. The deployment
    # control values are never supplied by the client.
    values = tuple(dict.fromkeys([memory.threshold, *(memory.with_threshold(n).threshold for n in choices)]))
    if len(values) > 64:
        raise ValueError("too many compaction thresholds")
    return values if len(values) > 1 else ()


def catalog(live, policy, support, *, scale, audio, thresholds, caps, defaults):
    """Offer only editable values the selected engine and local policy can honor."""
    sampling = live.sampling.apply(defaults, supports_reset=caps.reset_on_frame)
    typing = caps.stream_type and supports_typing(support.action_protocols, live.actions,
                                                   live.sampling.streams)
    prefs = Preferences(live.model.name, live.language, float(live.cadence.hz),
                        live.cadence.early, scale, sampling.thinking,
                        typing,
                        live.actions.show_progress, live.early_voice, sampling.reset_on_frame,
                        continuous_task=live.continuous_task)
    # Streaming support is determined by the engine.
    blocked = {"stream_type"}
    if not audio or not (policy.get("asr_en_socket") or policy.get("recognizer_en")):
        blocked.add("asr_language")
    if not thresholds:
        blocked.add("compaction")
    if not caps.reset_on_frame:
        blocked.add("reset_on_frame")
    editable = tuple(k for k in policy.get("editable", ()) if k not in blocked)
    max_thinking = min(policy.get("max_thinking", prefs.thinking), sampling.max_tokens - 1)
    if max_thinking < prefs.thinking:
        raise ValueError("max_thinking must cover the effective thinking budget. "
                         "Reduce --thinking-budget or raise --max-thinking.")
    return DesktopCatalog(
        prefs, editable, max_thinking,
        audio, policy.get("allow_input") is True and prefs.stream_type,
        policy.get("allow_overlay") is True, support, thresholds=thresholds,
        suggested_thinking=_thinking_choices(policy, max_thinking, prefs.thinking))


def apply_preferences(settings, prefs):
    """Apply an already checked request without mutating deployment defaults."""
    actions = replace(settings.actions, show_progress=prefs.show_progress)
    memory = settings.memory
    if prefs.compaction is not None:
        memory = memory.with_threshold(prefs.compaction)
    return replace(settings, memory=memory, language=prefs.language, actions=actions,
                   continuous_task=prefs.continuous_task,
                   early_voice=prefs.early_voice, cadence=replace(settings.cadence, early=prefs.early),
                   sampling=replace(settings.sampling, thinking=prefs.thinking,
                                    reset_on_frame=prefs.reset_on_frame))
