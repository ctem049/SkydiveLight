"""An ordered public tool call shared by the CLI and semantic history."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Tool:
    revision: int
    call_id: str
    name: str
    arguments: str

    def message(self):
        return {"id": self.call_id, "type": "function",
                "function": {"name": self.name, "arguments": self.arguments}}
