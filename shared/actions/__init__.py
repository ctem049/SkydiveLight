"""The model vocabulary ends at this boundary. Points are source pixels."""
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Operation:
    """Untrusted protocol fields. Only validated commands may reach a device."""
    name: str
    args: dict
    batch_start: bool = field(default=False, kw_only=True)

    def payload(self):
        if self.name == "timeline" and isinstance(self.args["motions"], tuple):
            return {"motions": [motion.payload() for motion in self.args["motions"]]}
        return self.args


@dataclass(frozen=True, slots=True)
class ActionPlan:
    """One ordered dispatch. A failed step stops the remaining steps."""
    operations: tuple[Operation, ...]

    def __post_init__(self):
        if not 1 <= len(self.operations) <= 48:
            raise ValueError("invalid action plan")
        if any(type(op.name) is not str or type(op.args) is not dict or
               type(op.batch_start) is not bool
               for op in self.operations):
            raise ValueError("invalid operation fields")

    @property
    def compound(self):
        return len(self.operations) != 1 or self.operations[0].batch_start

    def payload(self):
        first = self.operations[0]
        if not self.compound:
            return first.name, first.payload()
        return "sequence", {"steps": [
            {"name": op.name, "arguments": op.payload(),
             **({"batch_start": True} if op.batch_start else {})} for op in self.operations
        ]}

    @classmethod
    def read(cls, name, args):
        if name != "sequence":
            return cls((Operation(name, args),))
        if type(args) is not dict or set(args) != {"steps"} or type(args["steps"]) is not list:
            raise ValueError("invalid sequence")
        if not 1 <= len(args["steps"]) <= 48:
            raise ValueError("invalid operation count")
        operations = []
        for row in args["steps"]:
            fields = {"name", "arguments"}
            if type(row) is not dict or set(row) not in (fields, fields | {"batch_start"}):
                raise ValueError("unexpected step fields")
            operations.append(Operation(row["name"], row["arguments"],
                                        batch_start=row.get("batch_start", False)))
        return cls(tuple(operations))
