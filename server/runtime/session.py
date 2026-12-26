"""Compose one authorized live connection. No device discovery or implicit model selection."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum

from inference.api import Engine, RGB, SessionOptions
from server.actions import ActionOptions
from server.actions.channels import Capacity
from server.actions.desktop import Desktop
from server.actions.protocol import ActionProtocol
from server.codex.transport import CLI
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.history import History
from server.memory.window import LongContext
from server.observation.display import Display
from server.observation.live import Cadence, Latest
from server.runtime.live import LiveRuntime
from server.speech import Recognizer
from server.speech.receipts import VoicePolicy
from shared.events import Grant, Video
from shared.protocol import ServerLink
from shared.protocol.preferences import DEFAULT_LANGUAGE, LANGUAGES
from shared.protocol.desktop import DesktopOffer, WINDOWS
from .policy import PROFILES


@dataclass(frozen=True, slots=True)
class SessionSettings:
    """User preferences. Capability negotiation and grant checks still apply."""
    model: Enum
    cadence: Cadence
    language: str = DEFAULT_LANGUAGE
    sampling: SessionOptions = SessionOptions()
    actions: ActionOptions = ActionOptions(
        type_paste=True, persistent_marks=True, timed_keys=True,
        input_ownership=True, key_holds=True, mouse_holds=True)
    manual_priority: bool = True
    early_voice: bool = True
    memory: LongContext | None = LongContext()
    queues: Capacity = Capacity()
    video_timeout: float = 3.
    media_reports: bool = False
    recent_results: int = 1
    continuous_task: bool = False

    def __post_init__(self):
        if not isinstance(self.model, Enum) or self.model.name not in PROFILES or not isinstance(self.cadence, Cadence):
            raise ValueError("model and cadence are required")
        if any(type(v) is not bool for v in (self.manual_priority, self.early_voice, self.media_reports,
                                             self.continuous_task)):
            raise ValueError("invalid live settings")
        if self.language not in LANGUAGES:
            raise ValueError("unsupported language")


@dataclass(frozen=True, slots=True)
class Endpoint:
    """Confirmed by the connection owner, independently from the requested settings."""
    display: Display | None
    actions: ActionOptions
    voice_receipts: bool
    offer: DesktopOffer | None = None

    @classmethod
    def from_offer(cls, offer: DesktopOffer, *, scale: str):
        """Derive the server endpoint only from the authenticated device's offer."""
        grant = offer.grant
        options = ActionOptions(
            stream_type=grant.input, type_paste=grant.input and offer.type_paste,
            model_captions=False, visual_replies=grant.overlay,
            persistent_marks=offer.persistent_marks, stream_say=grant.overlay,
            timed_keys=grant.input and offer.timed_keys,
            input_ownership=grant.input and offer.input_ownership,
            key_holds=grant.input and offer.key_holds,
            mouse_holds=grant.input and offer.mouse_holds)
        display = Display(offer.monitors, scale) if grant.video else None
        return cls(display, options, offer.voice_receipts, offer)

    def __post_init__(self):
        no_video = self.offer is not None and not self.offer.grant.video
        if ((not isinstance(self.display, Display) and not (no_video and self.display is None))
                or not isinstance(self.actions, ActionOptions)):
            raise ValueError("display and tool negotiation required")
        if type(self.voice_receipts) is not bool:
            raise ValueError("invalid voice negotiation")


@dataclass(frozen=True, slots=True)
class Live:
    harness: LiveHarness
    runtime: LiveRuntime
    observer: Latest
    compaction: str

    async def serve(self, link: ServerLink, speech: Recognizer):
        h = self.harness
        await self.runtime.serve(h.grant, link, harness=h, observer=self.observer, speech=speech)


def negotiate_actions(grant, settings, endpoint, caps, protocol=None):
    """Use the same authenticated offer and stream intersection before and after connecting."""
    priority = settings.manual_priority
    if endpoint.offer is not None:
        scale = endpoint.display.scale if endpoint.display else "fixed"
        if (endpoint.offer.grant != grant or
                endpoint != Endpoint.from_offer(endpoint.offer, scale=scale)):
            raise ValueError("endpoint differs from authenticated grant or capabilities")
        priority = endpoint.offer.manual_priority
    profile = endpoint.offer.device_profile if endpoint.offer is not None else WINDOWS
    actions = Desktop(grant.scope, protocol=protocol, manual_priority=priority, profile=profile,
                      clear_queue=bool(grant.input and endpoint.offer and endpoint.offer.clear_queue),
                      recent_limit=settings.recent_results, streams=settings.sampling.streams,
                      options=settings.actions.negotiated(endpoint.actions, caps))
    streams = actions.streams(grant)
    if endpoint.offer is not None and grant.input and "type" not in streams.kinds:
        raise PermissionError("desktop input requires streaming type")
    return actions, streams


def build(grant: Grant, settings: SessionSettings, endpoint: Endpoint, *,
          foreground: Engine, background: Engine | None,
          decode: Callable[[Video], Awaitable[RGB]], cli: CLI,
          protocol: ActionProtocol | None = None) -> Live:
    """Bind dependencies once for this grant. A new grant requires a new Live."""
    caps = foreground.capabilities
    if caps.model_id != settings.model.value or not caps.history_resume:
        raise ValueError("selected model or resumable history unavailable")
    if settings.sampling.reset_on_frame and not caps.reset_on_frame:
        raise ValueError("frame reset unavailable")
    actions, streams = negotiate_actions(grant, settings, endpoint, caps, protocol)
    sampling = settings.sampling.with_streams(streams)
    if settings.memory is not None and background is not None:
        memory = ContinuousHistory(grant.scope, foreground, sampling,
                                   background=background, policy=settings.memory)
        compaction = "enabled"
    else:
        memory = History(grant.scope, foreground, sampling)
        compaction = "disabled" if settings.memory is None else "no_background"

    harness = LiveHarness(grant, caps, actions, memory, language=settings.language,
                          cli=cli, capacity=settings.queues, continuous_task=settings.continuous_task)
    voice = None
    if grant.audio and endpoint.voice_receipts:
        voice = VoicePolicy(settings.early_voice, paired_early=PROFILES[settings.model.name].paired_voice)
    runtime = LiveRuntime(settings.cadence, voice=voice,
                          video_timeout=settings.video_timeout, media_reports=settings.media_reports)
    return Live(harness, runtime, Latest(grant.scope, decode, display=endpoint.display), compaction)
