"""One tool catalog per connection. Only public names are model-callable."""
from types import MappingProxyType

from inference.api import StreamPolicy
from shared.actions.dialects import SHORT_JS

from .protocol import CompoundProtocol, Tool, available
from .short_js import ShortJS


FRONTENDS = MappingProxyType({SHORT_JS.name: ShortJS})

CLEAR_QUEUE = Tool("clear_queue", "input",
                   "Cancel earlier queued desktop input and timers, stop ongoing input at a safe "
                   "boundary and release assistant-held keys and buttons. Cannot undo delivered "
                   "input. Does not pause the session. Call alone with {}.", {}, ())


def supports_typing(protocols, options, policy):
    """Discovery can offer input only if at least one configured tool can stream text."""
    return any("type" in tool.previews(options, policy)
               for name in protocols for tool in FRONTENDS[name].tools)


class ToolCatalog:
    def __init__(self, protocol, options, profile, streams, *, clear_queue=False):
        self.options = options
        if protocol is None:
            protocol = FRONTENDS[profile.dialect]()
        bind = getattr(protocol, "bind_options", None)
        self.protocol = bind(options, profile) if bind else protocol
        self.tools = {tool.name: tool for tool in self.protocol.tools}
        if len(self.tools) != len(self.protocol.tools):
            raise ValueError("duplicate tool")
        if clear_queue:
            if CLEAR_QUEUE.name in self.tools:
                raise ValueError("reserved queue control")
            self.tools[CLEAR_QUEUE.name] = CLEAR_QUEUE
        self.previews = {name: tool.previews(options, streams) for name, tool in self.tools.items()}
        self.channels = {name: tool.channel for name, tool in self.tools.items()}
        self.expand = None
        if isinstance(self.protocol, CompoundProtocol):
            if self.channels.keys() & self.protocol.lanes.keys():
                raise ValueError("internal lane shadows a model tool")
            self.channels.update(self.protocol.lanes)
            self.expand = self.protocol.routes

    def streams(self, grant) -> StreamPolicy:
        """Model-facing names and literal kinds allowed for this particular grant."""
        allowed = available(grant, self.options)
        enabled = {"type": allowed["input"], "say": allowed["overlay"],
                   "action": allowed["input"] or allowed["overlay"]}
        names, kinds = [], set()
        for name, declared in self.previews.items():
            active = {k for k in declared if enabled[k]}
            if active and allowed[self.channels[name]]:
                names.append(name)
                kinds.update(active)
        return StreamPolicy(tuple(names), tuple(sorted(kinds)))

    def declarations(self, grant):
        enabled = available(grant, self.options)
        tools = []
        for t in self.tools.values():
            if enabled[t.channel]:
                schema = t.schema(persistent_marks=self.options.persistent_marks)
                if t.channel == "compound":
                    schema["function"]["description"] = self.protocol.describe(grant, self.options)
                tools.append(schema)
        return tools
