"""Opt-in real tokenizer and vLLM parser check. No model generation or devices."""

import argparse
import json
from pathlib import Path

from inference.api import Delta, ToolFragment
from inference.models import CONFIGS, Model
from inference.vllm_backend.compatibility import check_runtime
from inference.vllm_backend.engine import VLLM
from tests.engine.public_fixtures import wire


def verify(backend):
    """Tokenize deterministic public envelopes, including multibyte literals."""
    model = backend.template.model
    text = "ready 准备好"
    for name, key, source in (
        ("say", "text", text),
        ("js", "code", f"type('{text}')"),
    ):
        schema = {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]}
        tools = [{"type": "function", "function": {"name": name, "parameters": schema}}]
        parser = backend.parser(tools)
        opened, closed = wire(model, name, key, source)
        private = backend.parser(tools)
        example = backend.template._encode("example " + opened + closed + " hidden</think>Done")
        visible = private.feed(Delta("private", 0, 1, example, 0, "stop"))
        private.reconcile("private", ())
        if any(isinstance(e, ToolFragment) for e in visible) or "".join(e.text for e in visible) != "Done":
            raise RuntimeError("tool example escaped private reasoning")
        ids = backend.template._encode("</think>" + opened + closed)
        if backend.template.end not in ids:
            raise RuntimeError("tokenizer misses reasoning boundary")
        events = []
        for token in ids:
            events.extend(parser.feed(Delta("probe", 0, 1, (token,), 0, None)))
        calls = [event for event in events if isinstance(event, ToolFragment)]
        parser.reconcile("probe", tuple(c for c in calls if c.phase != "delta"))
        receipt = dict(role="tool", tool_call_id="probe/0", content="acknowledged123")
        tail = backend.template.continuation([receipt], "next456", None)
        decoded = backend.template.tokenizer.decode(tail.ids, skip_special_tokens=False)
        if decoded.index("acknowledged123") > decoded.index("next456"):
            raise RuntimeError("native template reordered results")
        assistant = dict(role="assistant", content="", tool_calls=[
            dict(id="probe/0", type="function",
                 function=dict(name=name, arguments=json.dumps({key: source})))])
        rebuilt = backend.template.initial([dict(role="user", content="first"), assistant,
                                            receipt, dict(role="user", content="next456")], tools=tools)
        if "acknowledged123" not in backend.template.tokenizer.decode(rebuilt.ids, skip_special_tokens=False):
            raise RuntimeError("native template lost a receipt")
        if (len(calls) < 2 or calls[-1].phase != "commit"
                or any(x.phase != "delta" for x in calls[:-1])
                or "".join(x.text for x in calls if x.stream != "action") != text
                or json.loads(calls[-1].arguments_json) != {key: source}
                or any(e.text.strip() for e in events if not isinstance(e, ToolFragment))):
            raise RuntimeError(f"{name} native stream did not reconcile")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=["qwen", "deepseek"], required=True)
    cli.add_argument("--tokenizer", type=Path, required=True)
    cli.add_argument("--version", required=True)
    cli.add_argument("--trust-local-tokenizer", action="store_true")
    args = cli.parse_args()
    if not args.tokenizer.is_dir():
        cli.error("local tokenizer directory required")
    check_runtime(args.version)
    from vllm.tokenizers import get_tokenizer

    model = Model[args.model.upper()]
    from inference.vllm_backend.engine import engine_options
    opts = engine_options(model, args.tokenizer, trust_local_tokenizer=args.trust_local_tokenizer)
    tokenizer = get_tokenizer(str(args.tokenizer.resolve()), local_files_only=True,
                              tokenizer_mode=opts.get("tokenizer_mode", "auto"),
                              trust_remote_code=opts.get("trust_remote_code", False))

    class Local:
        def get_tokenizer(self):
            return tokenizer

    backend = VLLM(model, Local(), 1)
    verify(backend)
    from inference.api import RGB
    frame = RGB(1, 256, 256, bytes(256 * 256 * 3))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Test"}]}]
    profiles = set()
    for effort in ("low", "high", "max" if model is Model.DEEPSEEK else "xhigh"):
        tested = VLLM(model, Local(), 1, reasoning_effort=effort)
        profiles.add(tested.template.initial(messages, [frame]).ids)
        tested.template.update("New observation", frame)
    if len(profiles) != 3:
        raise RuntimeError("requested reasoning effort did not change model input")
    print(f"{model.value} vLLM {args.version} local tokenizer and tools passed, no generation")


if __name__ == "__main__":
    main()
