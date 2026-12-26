"""Lower one literal program to authorized lanes while preserving its public ticket."""
from copy import copy
from dataclasses import replace

from shared.events.overlay import ANNOTATION_SECONDS, LINE_POINTS, PINNED_SECONDS, PINNED_LIMIT
from shared.actions import Operation
from shared.actions.capabilities import InputCapabilities
from ..guidance import start_menu
from ..grammar import Limits
from ..protocol import Prefix, Route, Tool, annotation, arguments, available, plain, text_delta
from .compiler import compile_input
from .literals import MAX_CALLS, Reader
from .syntax import SHAPE_GUIDE, desktop_calls, guidance, input_summary

_TOOL = Tool("js", "compound", "Literal desktop calls only. Never execute scripts.",
             {"code": {"type": "string", "minLength": 1, "maxLength": 65536,
                       "description": "Separate literal calls by semicolons or newlines. "
                                      "A closing parenthesis can dispatch a call immediately."}},
             ("code",), ("type", "say", "action"))


_SPECIAL = {"type", "say", "annotate", "group", "wait"}

_GROUP_HINT = ("For precise timing use group(() => { key('w',1200); key('space',150,{at:300}); }). "
               "Only keyboard, pointer and delay calls inside. The outer ) seals the whole group. "
               "It is validated before it starts. at is in ms from group start. No nesting or rollback. "
               "Outside group, at uses the start of consecutive motions. Late steps run ASAP and "
               "can overlap earlier input. Omit at to wait for previous inputs.")


def _program_body(calls, *, streamed=False):
    """A final wait yields no device operation. Keep it in the original ticket."""
    if not streamed and len(calls) == 1:
        return calls
    if any(name == "release" for name, _ in calls):
        raise ValueError("release must stand alone")
    for i, (name, args) in enumerate(calls):
        if name == "wait":
            if args or i != len(calls) - 1:
                raise ValueError("wait() must be last and take no arguments")
            return calls[:-1]
    return calls


def _groups(calls):
    pending = []
    for name, args in calls:
        if name not in _SPECIAL:
            pending.append((name, args))
            continue
        if pending:
            yield "timeline", pending
            pending = []
        if name == "group":
            if any(k == "release" for k, _ in args):
                raise ValueError("release must stand alone")
            yield "timeline", args
        else:
            yield name, args
    if pending:
        yield "timeline", pending


def _text(kind, args, default_delay):
    if len(args) == 1 and type(args[0]) is str:
        data = {"text": args[0]}
        if kind == "type":
            data["delay_ms"] = default_delay
        return data
    if kind == "type" and len(args) == 2 and type(args[0]) is dict and type(args[1]) is str:
        opts = args[0]
        delay, clear = opts.get("interval", default_delay), opts.get("clearmodifiers", False)
        if (set(opts) - {"interval", "clearmodifiers"} or type(delay) is not int
                or not 0 <= delay <= 100 or type(clear) is not bool):
            raise ValueError("invalid typing policy")
        return dict(text=args[1], delay_ms=delay, clearmodifiers=clear)
    raise ValueError("invalid literal text")


class ShortJS:
    platform = "windows"
    instruction = "Short literal calls through js(code)."
    tools = (_TOOL,)
    lanes = {"timeline": "input", "type": "input", "say": "overlay",
             "annotate": "overlay", "wait": "wait"}

    wait_instruction = "wait() inside js"
    caption_instruction = "say(text) inside js"

    def __init__(self, limits: Limits = Limits()):
        self.limits = limits

    def bind_options(self, options, profile):
        bound = copy(self)
        bound.platform = profile.platform
        bound.input_caps = InputCapabilities.resolve(options, timeline=profile.timeline,
                                                     extra_keys=profile.extra_keys)
        return bound

    def describe(self, grant, options):
        allowed = available(grant, options)
        examples = ["wait()"]
        if allowed["input"]:
            key = "key('space',150)" if self.input_caps.timeline else "key('space')"
            examples.extend([key, "click(80,50)", "type('hello')"])
        if allowed["overlay"]:
            examples.append("say('Hello')")
        lines = ["Literal calls only, never scripts. Examples include " + ", ".join(examples) + "."]
        lines.append("In streaming mode each top-level call can run as soon as its ) closes, before js ends. "
                     "Failed input stops later inputs in this js only. If interrupted, "
                     "check feedback and never repeat dispatched calls or typed prefixes.")
        lines.append("Feedback numbers top-level steps from 1, including captions. A group is one step. "
                     "Group motion numbers follow source order, even when timers overlap. "
                     "Queued or running does not prove input delivery. Completed means device input only. "
                     "Check a later frame for the visible result.")
        if allowed["overlay"]:
            lines.append(SHAPE_GUIDE)
        if allowed["input"] and self.input_caps.timeline:
            lines.append(_GROUP_HINT)
            lines.append("Use release() alone.")
        if allowed["wait"]:
            lines.append("Use wait() alone or once at the end. A trailing wait() adds no delay.")
        return " ".join(lines)

    def _literal(self, kind, args, f, prefix, view):
        if kind in ("type", "say"):
            if f.stream and len(args) != 1:
                raise ValueError("stream policy changed")
            data = _text(kind, args, self.limits.type_delay_ms)
            if kind == "type" and f.delay_ms is None:
                f = replace(f, delay_ms=data["delay_ms"])
            ops = text_delta(f, prefix, kind, self.limits, data)
            if not ops and not prefix.text:
                raise ValueError("empty text")
            return ops
        plain(f)
        if kind == "annotate" and len(args) == 1 and type(args[0]) is dict:
            return [annotation(args[0], view, self.limits)]
        if kind == "wait" and not args:
            return [Operation("wait", {})]
        if kind == "timeline" and view:
            return compile_input(args, view, self.platform, self.input_caps)
        raise ValueError("invalid literal call")

    def routes(self, f, view, grant, options, prefix, *, streams, program=None):
        """A full call, or only the new, validated part of an open call."""
        if not grant.video or f.name != "js":
            raise ValueError("undeclared tool")
        if f.stream is not None and f.stream not in _TOOL.streams:
            raise ValueError("invalid stream")
        if program is not None:
            if f.stream != "action" or "action" not in streams:
                raise ValueError("unexpected statement stream")
            start = program.steps
            calls = self._advance(f, program)
            if not calls:
                return ()
            # The first statement may be sealing previously delivered literal text.
            f = replace(f, phase="commit", stream=None, offset=0, text="", arguments_json=None)
            parts = self._compile(calls, f, view, grant, options, Prefix() if start else prefix, start)
            program.steps += len(calls)
            return parts
        if f.stream == "action":
            raise ValueError("missing program state")
        if f.phase != "commit":
            if f.stream is None:
                raise ValueError("only literal text streams")
            if f.phase == "delta" and f.stream not in streams:
                return ()
            return (Route(replace(f, name=f.stream), summary=f"step 1 {f.stream}", public_name=_TOOL.name),)
        data = arguments(f)
        stream = f.stream
        if set(data) != {"code"}:
            raise ValueError("one code field required")
        if stream and stream not in streams:
            f = replace(f, stream=None, text="", offset=0, delay_ms=None, clear_modifiers=False)
        calls = _program_body(desktop_calls(Reader(data["code"]).calls()))
        return self._compile(calls, f, view, grant, options, prefix)

    @staticmethod
    def _advance(f, program):
        if (type(f.offset) is not int or f.offset != len(program.source)
                or f.clear_modifiers or f.delay_ms is not None):
            raise ValueError("invalid statement boundary")
        if f.phase == "delta" and f.arguments_json is None and type(f.text) is str and f.text.endswith(")"):
            source = program.source + f.text
        elif f.phase == "commit" and not f.text and program.count:
            data = arguments(f)
            if set(data) != {"code"} or type(data["code"]) is not str or not data["code"].startswith(program.source):
                raise ValueError("altered program")
            source = data["code"]
            program.sealed = True
        else:
            raise ValueError("interrupted or invalid program")
        # Parse only the suffix. The retained prefix is immutable, even at native commit.
        reader = Reader(source)
        remaining = desktop_calls(reader.calls(after=len(program.source)))
        if not remaining and program.sealed:
            return ()
        if not program.sealed and len(remaining) != 1:
            raise ValueError("expected one independent statement")
        if program.trailing_wait:
            raise ValueError("wait() must be last and take no arguments")
        body = _program_body(remaining, streamed=True)
        program.trailing_wait = len(body) != len(remaining)
        # Validate the entire wire prefix and count the wait even when it has
        # no lane. A final commit must still match all published characters.
        program.count += reader.count
        if program.count > MAX_CALLS:
            raise ValueError("program limit")
        program.source = source
        if not body:
            return ()
        remaining = body
        program.same_clock = program.motion and remaining[0][0] not in _SPECIAL
        program.motion = remaining[-1][0] not in _SPECIAL
        program.lanes += len(list(_groups(remaining))) - int(program.same_clock)
        if program.lanes > 8:
            raise ValueError("program limit")
        return remaining

    def _compile(self, calls, f, view, grant, options, prefix, start=0):
        if not self.input_caps.timeline and any(k == "group" for k, _ in calls):
            raise ValueError("timed input unavailable")
        stream = f.stream
        allowed = available(grant, options)
        parts = []
        inputs = []
        input_index = None
        for i, (kind, args) in enumerate(_groups(calls)):
            if i >= 8:
                raise ValueError("too many lane changes")
            if not i and stream and kind != stream:
                raise ValueError("stream changed")
            lane = self.lanes[kind]
            if not allowed[lane]:
                raise ValueError("lane not authorized")
            event = replace(f, name=kind, arguments_json=None)
            if i:
                event = replace(event, stream=None, text="", offset=0, delay_ms=None, clear_modifiers=False)
            state = Prefix() if i else prefix
            ops = self._literal(kind, args, event, state, view)
            if not options.persistent_marks and any("persistent" in op.args for op in ops):
                raise ValueError("persistent marks unavailable")
            if lane == "input":
                if input_index is None:
                    input_index = len(parts)
                    parts.append(Route(event, start + i, (), state))
                if not ops:
                    # Empty terminal after an entirely delivered text prefix.
                    ops = [Operation("type", dict(text="", delay_ms=state.delay_ms))]
                inputs.extend(ops)
            else:
                parts.append(Route(event, start + i, tuple(ops), state))
        if input_index is not None:
            if len(inputs) == 1 and inputs[0].name == "type" and not inputs[0].args["text"]:
                inputs.clear()
            parts[input_index] = replace(parts[input_index], operations=tuple(inputs), public_name=_TOOL.name,
                                         summary=input_summary(calls, start))
        return tuple(parts)

    def guidance(self, grant, options, language, *, streams):
        lines = ["Use the js tool with one code string for desktop calls. No await, loops, variables or scripts. "
                 "wait() yields to the next observation. Never use F8, F9 or F10."]
        allowed = available(grant, options)
        if allowed["input"]:
            if self.platform == "windows":
                lines.append(start_menu("key('ctrl+Escape')"))
            lines.append(guidance("cmd" if self.platform == "macos" else "ctrl", self.input_caps))
            if "type" in streams:
                lines.append("Prefer standalone type('literal') to stream before closure. "
                             "After interruption never repeat a delivered prefix.")
        if allowed["overlay"]:
            lines.append("Use say('short reply') alone for on-screen text. No speech, reasoning, "
                         "duplicate reply or standby narration.")
            lines.append(SHAPE_GUIDE)
            lines.append("Keep the whole mark inside the visible image, excluding padding. "
                         "For a rectangle use box(52,38,148,82). "
                         "For a 96 by 44 oval centered at (100,60), use ellipse(100,60,48,22,{color:'red'}). "
                         "Optional last object: color (mint, blue, red, yellow), text. "
                         "For arrows use annotate({shape:'arrow',points:[[10,20],[90,60]]}) from tail to tip. "
                         f"For line use 2-{LINE_POINTS} vertices, for label one point and text. "
                         "Raw annotate box/circle points are two opposite corners, never center and size. "
                         f"User-only marks last {ANNOTATION_SECONDS} seconds without changing focus. "
                         "Clear all with annotate({shape:'clear',points:[]}).")
            if options.persistent_marks:
                lines.append(f"Use persistent:true for up to {PINNED_LIMIT} marks lasting {PINNED_SECONDS} seconds each.")
        if allowed["input"] and allowed["wait"]:
            lines.append("操作后可直接结束，也可在末尾附加一次无参数的 wait()，不会额外等待。"
                         if language == "zh" else
                         "End after the action or append one final wait() with no arguments or extra delay.")
        return " ".join(lines)

    def decode(self, f, prefix, view):
        # A live delta carries no program. The commit is compiled above exactly once.
        if f.name == "type" and f.delay_ms is None:
            f = replace(f, delay_ms=self.limits.type_delay_ms)
        if f.name not in ("type", "say") or f.phase != "delta":
            raise ValueError("expected streaming text")
        return text_delta(f, prefix, f.name, self.limits, None)
