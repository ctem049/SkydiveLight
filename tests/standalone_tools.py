"""Minimal standalone tools used to test the protocol extension interface."""
from copy import copy

from server.actions.grammar import Limits
from server.actions.protocol import Tool, annotation, arguments, plain, text_delta
from server.observation.live import to_source
from shared.actions import Operation
from shared.events.overlay import CAPTION_LIMIT


_WAIT = Tool("wait_for_observation", "wait", "Yield until the next ordinary observation.",
             {}, ())
_SAY = Tool("say", "overlay", "Show a short plain-text reply as a rolling on-screen caption. No typing or audio.",
            {"text": {"type": "string", "minLength": 1, "maxLength": CAPTION_LIMIT}}, ("text",), ("say",))


class Structured:
    platform = "windows"
    wait_instruction = "wait_for_observation()"
    caption_instruction = "say(text)"

    def bind_options(self, options, profile):
        bound = copy(self)
        bound.platform = profile.platform
        return bound

    instruction = "Use click with integer pixels in the observed frame, type for text and say for captions only."

    def guidance(self, grant, options, language, *, streams):
        parts = []
        if grant.video and grant.input:
            parts.append("用 click 指定画面整数像素，用 type 输入原文。" if language == "zh"
                         else "Use click for integer image pixels and type for literal text.")
        if grant.video and grant.overlay and options.visual_replies:
            parts.append("say 仅显示纯文本字幕。" if language == "zh"
                         else "Use say only for plain on-screen captions.")
        return " ".join(parts)

    tools = (Tool("click", "input", "Click a pixel in the observed model image.",
                  {"x": {"type": "integer"}, "y": {"type": "integer"}}, ("x", "y")),
             Tool("type", "input", "Type literal text.", {"text": {"type": "string"}}, ("text",), ("type",)),
             _SAY, _WAIT)

    def __init__(self, limits: Limits = Limits()):
        self.limits = limits

    def decode(self, fragment, prefix, view):
        f = fragment
        args = arguments(f) if f.phase == "commit" else None
        if f.name in ("say", "type"):
            if args is not None and set(args) != {"text"}:
                raise ValueError("expected text")
            return text_delta(f, prefix, f.name, self.limits, args)
        plain(f)
        if f.name == "annotate" and args is not None:
            return [annotation(args, view, self.limits)]
        if f.name == _WAIT.name and args == {}:
            return [Operation("wait", {})]
        if f.name == "click" and args is not None and set(args) == {"x", "y"}:
            x, y = to_source(view, **args)
            return [Operation("click", {"x": x, "y": y})]
        raise ValueError("invalid tool")
