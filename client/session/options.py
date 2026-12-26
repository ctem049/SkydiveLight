"""Settings and sinks fixed before creating a session. Never grant device access."""
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from math import isfinite
from types import MappingProxyType
from typing import NamedTuple

from shared.events import AnnotationState, Overlay, SpeechAck
from shared.actions.dialects import SHORT_JS, dialect

from .. import defaults
from ..platform.capabilities import BUILTIN_CAPABILITIES
from ..input.contract import DEFAULT_INPUT, InputLimits, InputOptions


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionCallbacks:
    show: Callable[[Overlay], None] | None = None
    speech_ack: Callable[[SpeechAck], None] | None = None
    bind_local: Callable | None = None
    bind_annotations: Callable[[Callable[[AnnotationState], None]], None] | None = None
    status: Callable | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionPolicy:
    """Local transport deadlines and retry budgets. No device or user permission here."""
    retry_seconds: float = .5
    close_timeout: float = 3.
    connect_timeout: float = 15.
    capture_join_timeout: float = 2.
    audio_max_age_ms: int = 160
    audio_start_timeout: float = 8.
    audio_stall_timeout: float = 1.
    audio_retries: int = 2
    video_retries: int = 2

    def __post_init__(self):
        for timeout in (self.retry_seconds, self.close_timeout, self.connect_timeout, self.capture_join_timeout,
                        self.audio_max_age_ms, self.audio_start_timeout, self.audio_stall_timeout):
            if type(timeout) not in (float, int) or not isfinite(timeout) or timeout <= 0:
                raise ValueError("invalid session timeout")
        for count in (self.audio_retries, self.video_retries):
            if type(count) is not int or count < 0:
                raise ValueError("invalid retry budget")


DEFAULT_LIMITS = InputLimits()
DEFAULT_POLICY = SessionPolicy()


class _Budgets(NamedTuple):
    """Validated at launch, reusable across grants. Contains no user selection."""
    limits: InputLimits
    policy: SessionPolicy

    def for_grant(self, grant, options, settings, *, manual_priority, transport,
                  persistent_marks=defaults.PERSISTENT_MARKS) -> "SessionPlan":
        """Only confirmed local choices enter a session, never flags from a previous grant."""
        approved = settings.for_grant(grant, manual_priority=manual_priority, transport=transport,
                                      persistent_marks=persistent_marks)
        return self.bind(options, approved)

    def bind(self, options, choices, **overrides) -> "SessionPlan":
        """Bind a new selection without revisiting the launch configuration."""
        if overrides.keys() - _CHOICES:
            raise TypeError("unknown session option")
        if not isinstance(options, InputOptions):
            raise ValueError("input capabilities must be negotiated")
        return SessionPlan(options=options, limits=self.limits, policy=self.policy,
                           **{k: overrides.get(k, getattr(choices, k)) for k in _CHOICES})


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionChoices:
    """Grant-scoped choices. These are not configurable transport or device limits."""
    manual_priority: bool = defaults.MANUAL_PRIORITY
    transport: str = "canvas"
    persistent_marks: bool = defaults.PERSISTENT_MARKS
    audio_enabled: bool = True
    wait_for_asr: bool = False

    def for_grant(self, grant, *, manual_priority, transport, persistent_marks=defaults.PERSISTENT_MARKS):
        return replace(self, manual_priority=manual_priority, transport=transport,
                       persistent_marks=grant.overlay and persistent_marks,
                       audio_enabled=grant.audio and self.audio_enabled, wait_for_asr=grant.audio)


DEFAULT_CHOICES = SessionChoices()

CLIENT_FLAGS = MappingProxyType({
    "preflight": defaults.PREFLIGHT,
    "allow_overlay": defaults.ALLOW_OVERLAY,
    "persistent_marks": DEFAULT_CHOICES.persistent_marks,
})


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionPlan(SessionChoices):
    """Everything needed by the session, after local selection. No native or UI fields."""
    options: InputOptions
    limits: InputLimits
    policy: SessionPolicy


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionSettings(SessionChoices):
    """Only this boundary accepts flat launch keywords. The domains own the defaults."""
    frame_age_s: int | None = field(default=DEFAULT_LIMITS.frame_age_s, metadata={"owner": InputLimits})
    action_lifetime_s: int = field(default=DEFAULT_LIMITS.action_lifetime_s, metadata={"owner": InputLimits})
    audio_max_age_ms: int = field(default=DEFAULT_POLICY.audio_max_age_ms, metadata={"owner": SessionPolicy})
    video_retries: int = field(default=DEFAULT_POLICY.video_retries, metadata={"owner": SessionPolicy})

    @classmethod
    def from_local(cls, app):
        # Do not accept native identity, approval or transport overrides from TOML.
        return cls(**{key: app[key] for key in _LOCAL_LIMITS if key in app})

    def bind(self, options, *, limits=None, policy=None, **overrides) -> SessionPlan:
        """Resolve once, before preflight or acquiring handles. No implicit authority."""
        return self.resolve(limits=limits, policy=policy).bind(options, self, **overrides)

    def resolve(self, *, limits=None, policy=None) -> _Budgets:
        if limits is None:
            limits = self.limits()
        if policy is None:
            policy = self.policy()
        if not isinstance(limits, InputLimits) or not isinstance(policy, SessionPolicy):
            raise TypeError("expected InputLimits and SessionPolicy")
        return _Budgets(limits, policy)

    def _local_values(self, domain):
        return {k: getattr(self, k) for k, owner in _LOCAL_LIMITS.items() if owner is domain}

    def limits(self):
        return _updated(DEFAULT_LIMITS, self._local_values(InputLimits))

    def policy(self):
        return _updated(DEFAULT_POLICY, self._local_values(SessionPolicy))


def _agrees(options, values):
    # Numeric equality alone would let a boolean masquerade as an integer.
    return all(type(actual := getattr(options, key)) is type(value) and actual == value
               for key, value in values.items())


def _updated(options, values):
    return options if _agrees(options, values) else replace(options, **values)


def configured_target(app):
    """The owner-facing monitor spelling denotes exactly one display on the wire."""
    target = app.get("target")
    return "display" if target == "monitor" else target


_INPUT_FIELDS = frozenset(f.name for f in fields(InputOptions)) - {"platform"}
_CHOICES = frozenset(f.name for f in fields(SessionChoices))
_LOCAL_LIMITS = {f.name: f.metadata["owner"] for f in fields(SessionSettings) if "owner" in f.metadata}


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    """The hardware limits stay fixed across changes of model or action language."""
    options: InputOptions
    configured_game: bool = False

    @staticmethod
    def declared(config):
        """Extract explicit input values. Never infer unrequested capabilities."""
        app = config["client"]
        for key in CLIENT_FLAGS:
            if key in app and type(app[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        raw = config.get("input", {})
        if not isinstance(raw, dict):
            raise ValueError("expected input configuration table")
        values = raw.copy()
        if "extra_keys" in values:
            if not isinstance(values["extra_keys"], list):
                raise ValueError("expected a list of extended key names")
            values["extra_keys"] = tuple(values["extra_keys"])
        if values.keys() - _INPUT_FIELDS:
            raise ValueError("unknown input setting")
        return values

    @classmethod
    def check_selection(cls, config, options, profile):
        """A confirmed headless device can be checked, never reconfigured by a file."""
        app = config["client"]
        if app.get("platform") != profile.platform or options.platform != profile.platform:
            raise ValueError("headless device platform mismatch")
        if ("target" in app and configured_target(app) != profile.target
                or app.get("action_protocol", profile.dialect) != profile.dialect):
            raise ValueError("configuration differs from approved headless target")
        if not _agrees(options, cls.declared(config)) or not options.matches_profile(profile):
            raise ValueError("device options differ from approved headless selection")

    @classmethod
    def from_config(cls, config, *, capabilities=None):
        app = config["client"]
        platform = app.get("platform", DEFAULT_INPUT.platform)
        if app.get("action_protocol", SHORT_JS.name) != SHORT_JS.name:
            raise ValueError("Only short_js is supported. Remove client.action_protocol.")
        values = cls.declared(config)
        values["platform"] = platform
        if capabilities is None:
            capabilities = BUILTIN_CAPABILITIES.get(platform)
        if capabilities is None or capabilities.platform != platform:
            raise ValueError("capability platform mismatch")

        # Defaults follow the device. Preserve explicit requests for admission checks.
        def enabled(name):
            return getattr(DEFAULT_INPUT, name) and name in capabilities.features

        for name in ("timed_keys", "input_ownership", "type_paste", "game_mode"):
            values.setdefault(name, enabled(name))
        timed = values["timed_keys"] and values["input_ownership"]
        values.setdefault("key_holds", enabled("key_holds") and timed)
        values.setdefault("mouse_holds", enabled("mouse_holds") and values["key_holds"])
        values.setdefault("timeline", enabled("timeline") and timed)
        options = _updated(DEFAULT_INPUT, values)
        SHORT_JS.check_timing(options.timeline)
        return cls(options, "game_mode" in config.get("input", {}))

    def select(self, protocol, *, local=None):
        options = self.options
        if local is not None and local.action_protocol != protocol:
            raise ValueError("input language differs from approved selection")
        dialect(protocol).check_timing(options.timeline)
        values = {}
        if local is not None:
            values.update(type_paste=local.type_paste, game_mode=local.game_mode)
        return _updated(options, values)


def selected_microphone(devices, key):
    """Only an unambiguous match is eligible for local confirmation."""
    matches = [m for m in devices if (m.default if key == "default" else m.endpoint_id == key)]
    return matches[0] if len(matches) == 1 else None


def check_microphone(selected, devices):
    if selected is None or not any(
            (m.endpoint_id, m.name) == (selected.endpoint_id, selected.name) for m in devices):
        raise PermissionError("authorized microphone no longer available")
