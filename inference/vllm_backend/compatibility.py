"""Validate the installed upstream API before loading local weights."""

import inspect


def check_runtime(expected_version: str):
    import vllm
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.request import Request, RequestStatus, StreamingUpdate

    if not expected_version or vllm.__version__ != expected_version:
        raise RuntimeError(f"expected vLLM {expected_version}, got {vllm.__version__}")
    from vllm.tokenizers import cached_tokenizer_from_config
    from vllm.v1.engine.output_processor import StreamingInputOutputCollector

    if not callable(cached_tokenizer_from_config) or not hasattr(StreamingInputOutputCollector, "put"):
        raise RuntimeError("missing tokenizer or segment-preserving output collector")
    for name, params in {
        "add_request": ("self", "request"),
        "_update_request_with_output": ("self", "request", "new_token_ids", "is_stale"),
        "_update_request_as_session": ("self", "session", "update"),
        "_free_request_blocks": ("self", "request"),
        "_refresh_queued_workload": ("self", "request"),
    }.items():
        func = getattr(AsyncScheduler, name, None)
        if func is None or tuple(inspect.signature(func).parameters) != params:
            raise RuntimeError(f"incompatible V1 scheduler hook: {name}")
    fields = {"sampling_params", "max_tokens", "prompt_token_ids", "mm_features"}
    if (not fields.issubset(getattr(StreamingUpdate, "__dataclass_fields__", {}))
            or not hasattr(RequestStatus, "WAITING_FOR_STREAMING_REQ")
            or not hasattr(Request, "get_max_cache_hit_length")):
        raise RuntimeError("incompatible V1 streaming session")
    from vllm.platforms import current_platform
    return current_platform
