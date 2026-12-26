"""Cross-device values. All coordinates are source pixels, all times local monotonic ns."""

from dataclasses import dataclass
from typing import Literal

from .overlay import ANNOTATION_SECONDS, PINNED_SECONDS, PINNED_LIMIT, TEMPORARY_LIMIT


@dataclass(frozen=True, slots=True)
class Scope:
    """A new authorization or reconnect changes epoch. Old commands may never migrate."""

    session_id: str
    epoch: int


@dataclass(frozen=True, slots=True)
class Grant:
    scope: Scope
    video: bool
    audio: bool
    input: bool
    overlay: bool


@dataclass(frozen=True, slots=True)
class FrameRef:
    scope: Scope
    seq: int
    capture_id: str
    captured_ns: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class Video:
    """Encoded frame identified before transport. The codec is negotiated at connection."""

    frame: FrameRef
    data: bytes
    # First encoded capture in the current run of byte-identical source frames.
    # A scheduling hint only. Never reuse an old image, identity or grant.
    source_change_seq: int | None = None


@dataclass(frozen=True, slots=True)
class Audio:
    scope: Scope
    seq: int
    captured_ns: int
    duration_ns: int
    data: bytes
    epoch: int = 0
    # Capture flags: data discontinuity, position jump, invalid timestamp.
    discontinuity: int = 0
    sent_index: int = 0

    def __post_init__(self):
        if (type(self.discontinuity) is not int or not 0 <= self.discontinuity <= 7
                or type(self.sent_index) is not int or self.sent_index < 0):
            raise ValueError("invalid audio continuity metadata")


@dataclass(frozen=True, slots=True)
class SpeechAck:
    """The model produced output on this revision. Never an input or task confirmation."""

    scope: Scope
    utterance_id: str
    speech_revision: int
    request_id: str
    revision: int
    frame_seq: int | None
    early: bool


@dataclass(frozen=True, slots=True)
class Basis:
    """Model input that produced a decision. Ordinary revisions do not revoke actions."""

    request_id: str
    revision: int
    frame: FrameRef


@dataclass(frozen=True, slots=True)
class Action:
    action_id: str
    generation: int
    basis: Basis
    name: str
    arguments_json: str
    phase: Literal["single", "begin", "append", "commit", "cut"] = "single"
    offset: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class FollowingAction(Action):
    """An ordered input. Only consecutive motions may reuse an explicit time base."""
    after: str
    same_clock: bool


@dataclass(frozen=True, slots=True)
class Receipt:
    """Device execution facts only. Never evidence of a visible or correct result."""

    scope: Scope
    action_id: str
    generation: int
    status: Literal["completed", "partial", "cancelled", "unknown", "not_sent", "failed"]
    ended_ns: int | None
    reason: str = ""
    # Operation counts only, never character counts. None means no evidence.
    total: int | None = None
    confirmed: int | None = None
    uncertain: int | None = None
    holds_cleared: bool = False  # only for the explicit holds in this action
    all_holds_released: bool = False  # confirmed cleanup through this device action


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionReceipt(Receipt):
    """One terminal receipt. Positions refer to the original normalized motions."""
    members: tuple[Literal["done", "uncertain", "not_sent"], ...] = ()
    fault: int | None = None  # one-based. A refusal can follow an already emitted edge.
    late_ns: int = 0  # expired offset at admission, not a measured display latency


@dataclass(frozen=True, slots=True)
class Control:
    scope: Scope
    generation: int
    # manual/handoff report local ownership at the current generation. Their
    # timestamp and FrameRef.captured_ns must come from the same client clock.
    kind: Literal["pause", "resume", "cancel", "revoke", "manual", "handoff"]
    changed_ns: int | None = None
    audio_epoch: int | None = None


@dataclass(frozen=True, slots=True)
class ActionProgress:
    scope: Scope
    action_id: str
    generation: int
    stage: Literal["queued", "running"]
    changed_ns: int


@dataclass(frozen=True, slots=True)
class AudioBoundary:
    """End the preceding stream through this client sequence, then start epoch."""
    scope: Scope
    epoch: int
    mode: Literal["live", "paused", "muted", "failed"]
    through_seq: int


@dataclass(frozen=True, slots=True)
class VideoGap:
    scope: Scope
    through_seq: int


@dataclass(frozen=True, slots=True)
class MediaStatus:
    scope: Scope
    source: Literal["asr", "video"]
    status: Literal["ready", "unavailable", "applied", "incomplete", "listening", "final", "saved"]
    seq: int  # cumulative counter for video, period for ASR
    frame_seq: int | None = None  # exact decoded source, never derived from the counter
    speech_tail: str = ""

    def __post_init__(self):
        if self.speech_tail and (self.source != "asr" or self.status not in ("listening", "final", "saved")
                                 or len(self.speech_tail) > 80 or not self.speech_tail.isprintable()):
            raise ValueError("invalid speech notice")


@dataclass(frozen=True, slots=True)
class AnnotationState:
    """Canvas state change. No coordinates, pixels, labels or user input."""
    scope: Scope
    visible: int
    disappeared: bool

    def __post_init__(self):
        if (type(self.visible) is not int or not 0 <= self.visible <= TEMPORARY_LIMIT + PINNED_LIMIT
                or type(self.disappeared) is not bool):
            raise ValueError("invalid annotation state")


@dataclass(frozen=True, slots=True)
class Overlay:
    """Text or annotation on the Client, never OS keyboard input."""

    scope: Scope
    overlay_id: str
    kind: Literal["caption", "ink", "clear"]
    payload_json: str
    basis: Basis
