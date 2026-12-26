"""Validate tool intent and track execution separately from the inference request."""

from shared.actions.keys import check_holds
from dataclasses import dataclass, fields
from typing import Protocol, runtime_checkable

from inference.api import Capabilities, ToolFragment
from shared.events import Action, ActionProgress, AnnotationState, Control, FrameRef, Grant, Overlay, Receipt

from ..observation import View


@dataclass(frozen=True, slots=True)
class ActionOptions:
    """Negotiated endpoint capabilities. A grant alone cannot enable persistent holds."""

    stream_type: bool = True
    stream_say: bool = True
    type_paste: bool = False
    model_captions: bool = True
    visual_replies: bool = True
    persistent_marks: bool = False
    show_progress: bool = True
    timed_keys: bool = False
    input_ownership: bool = False
    key_holds: bool = False
    mouse_holds: bool = False
    stream_actions: bool = True

    def __post_init__(self):
        if any(type(getattr(self, f.name)) is not bool for f in fields(self)):
            raise ValueError("action capability must be boolean")
        if self.type_paste and not self.stream_type:
            raise ValueError("paste requires streaming type")
        if self.persistent_marks and not self.visual_replies:
            raise ValueError("persistent marks require visual replies")
        check_holds(self.timed_keys, self.input_ownership, self.key_holds, self.mouse_holds)

    def negotiated(self, endpoint: "ActionOptions", caps: Capabilities) -> "ActionOptions":
        """Intersect requested and confirmed settings before constructing a Desktop."""
        enabled = {f.name: getattr(self, f.name) and getattr(endpoint, f.name) for f in fields(self)}
        enabled["stream_type"] &= caps.stream_type
        enabled["stream_actions"] &= caps.stream_actions
        enabled["type_paste"] &= enabled["stream_type"]
        enabled["stream_say"] &= caps.stream_say and enabled["visual_replies"]
        return ActionOptions(**enabled)


@runtime_checkable
class Dispatcher(Protocol):
    def plan(
        self, fragment: ToolFragment, view: View, grant: Grant, generation: int,
    ) -> tuple[Action | Overlay, ...]:
        """Use the actual basis view. Only type/say can dispatch decoded prefixes."""
        ...

    def dispatched(self, action: Action) -> None: ...
    def not_sent(self, action: Action, reason: str) -> None: ...
    def progress(self, event: ActionProgress) -> None: ...
    def record(self, receipt: Receipt) -> None: ...
    def annotations(self, event: AnnotationState) -> None: ...
    def input_block(self, frame: FrameRef) -> str | None: ...
    def display_error(self, reason: str) -> None: ...
    def video_gap(self, through_seq: int) -> None: ...
    def feedback(self, frame: View) -> str:
        """Pending or final states and known elapsed times. No typing progress or screenshot."""
        ...
    def invalidate(self, control: Control) -> None:
        """Advance action authority independently of input revisions and memory switches."""
        ...
