"""Public Python assembly API for the installed inference backends."""
from dataclasses import dataclass

from inference.models import Model
from server.runtime.session import Endpoint, Live, SessionSettings, build

__all__ = ["Endpoint", "Live", "Settings", "build"]


@dataclass(frozen=True, slots=True)
class Settings(SessionSettings):
    """The launcher accepts only the model enum of the installed inference package."""
    model: Model

    def __post_init__(self):
        if not isinstance(self.model, Model):
            raise ValueError("model and cadence are required")
        SessionSettings.__post_init__(self)
