"""Resolve engine settings once, before vLLM allocates model or graph memory."""

from types import SimpleNamespace
from warnings import warn

from ..models import Model

# Keep visual prefill sizes independent of the number of simultaneous requests.
_SMALL = (1, 2, 4, *range(8, 257, 8))
_SCREEN = (640, 768, 896, 1024, 1088, 1152, 1280, 1536, 1792)
_PREFILL = {
    Model.QWEN: (*_SMALL, 272, 288, 304, 320, 416, *_SCREEN, 2176, 2432, 2944, 3328),
    Model.DEEPSEEK: (*_SMALL, *range(272, 513, 16), *_SCREEN, 2048),
}
_DECODE = (1, *range(2, 41, 2))


def normalize(model, tuning):
    """Apply dependent defaults to a copy, including profiles loaded without the CLI."""
    if not isinstance(tuning, dict):
        raise ValueError("engine tuning must be a table")
    values = tuning.copy()
    for name in ("max_num_seqs", "max_num_batched_tokens"):
        if name in values and (type(values[name]) is not int or values[name] < 1):
            raise ValueError(f"{name} must be a positive integer")
    if values.get("max_num_batched_tokens", float("inf")) < values.get("max_num_seqs", 1):
        raise ValueError("max_num_batched_tokens must cover max_num_seqs")
    memory = values.get("gpu_memory_utilization", 1)
    if type(memory) not in (int, float) or not 0 < memory <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if values.get("kv_cache_dtype") == "nvfp4":
        if model is not Model.QWEN:
            raise ValueError("the NVFP4 KV preset is specific to Qwen4")
        attention = values.get("attention_config", {})
        if not isinstance(attention, dict):
            raise ValueError("NVFP4 requires an attention_config table")
        values["attention_config"] = {"indexer_kv_dtype": "fp8", **attention}
        values.setdefault("prefix_match_unit", 64)
    return values


def _bounded(grid, limit):
    return [size for size in grid if size < limit] + [limit]


def desktop_graphs(model, opts):
    grid = _PREFILL[model]
    limit = min(grid[-1], opts.get("max_num_batched_tokens", grid[-1]),
                opts.get("max_model_len", grid[-1]))
    prefill = _bounded(grid, limit)
    if model is Model.DEEPSEEK:
        # Keep single and paired verification batches on the shared grid.
        width = 1 + opts.get("speculative_config", {}).get("num_speculative_tokens", 0)
        prefill = sorted(size for size in {*prefill, width, 2 * width} if size <= limit)
    graphs = dict(prefill_cudagraph_capture_token_sizes=prefill,
                  max_prefill_cudagraph_capture_tokens=limit)
    # DSpark and larger Qwen4 batches keep vLLM's decode grid.
    if model is Model.QWEN and opts["max_num_seqs"] <= _DECODE[-1]:
        graphs["decode_cudagraph_capture_request_sizes"] = _bounded(_DECODE, opts["max_num_seqs"])
    return graphs


def configure_graphs(model, opts, policy):
    if policy not in ("auto", "desktop", "vllm"):
        raise ValueError("graph_policy must be auto, desktop or vllm")
    if policy == "vllm":
        return
    if "compilation_config" in opts:
        raise ValueError("choose graph_policy or a custom compilation_config")
    if opts.get("enforce_eager"):
        return
    if model is Model.QWEN and not {"max_num_seqs", "max_num_batched_tokens"} <= opts.keys():
        raise ValueError("Qwen4 desktop graphs require max_num_seqs and max_num_batched_tokens")
    if model is Model.QWEN or policy == "desktop":
        opts["compilation_config"] = desktop_graphs(model, opts)


def _platform_graphs(model, opts, platform):
    defaults = getattr(platform, "get_cudagraph_capture_defaults", None)
    grid = getattr(platform, "get_prefill_cudagraph_capture_grid", None)
    if not callable(defaults) or not callable(grid) or "max_num_seqs" not in opts:
        return
    # The CUDA platform hook reads the scheduler's request ceiling. Avoid
    # constructing a second VllmConfig (and loading the tokenizer twice).
    scheduler = SimpleNamespace(max_num_seqs=opts["max_num_seqs"])
    try:
        native = defaults(SimpleNamespace(scheduler_config=scheduler))
        maximum = getattr(native, "max_prefill_tokens", None)
        if model is Model.DEEPSEEK:
            # Extend the short shared grid only. Platforms with separate prefill
            # and decode defaults already size both with the actual batch budget.
            shared = getattr(native, "legacy_max_tokens", None)
            if maximum is None and shared and shared <= 512:
                graphs = desktop_graphs(model, opts)
                if graphs["max_prefill_cudagraph_capture_tokens"] > shared:
                    opts["compilation_config"] = graphs
            return
        if maximum is None:
            return
        if maximum == 0:
            opts.pop("compilation_config")
            return
        limit = min(maximum, opts["max_num_batched_tokens"], opts.get("max_model_len", maximum))
        sizes = set(grid(limit, False))
    except (AttributeError, TypeError, NotImplementedError) as exc:
        warn(f"Platform graph hints unavailable ({type(exc).__name__}), keeping the model default")
        return
    # Preserve the platform's grid plus common visual deltas and initial prompts.
    sizes.update((1088, 1152, 2432, limit))
    graphs = opts["compilation_config"]
    graphs["prefill_cudagraph_capture_token_sizes"] = sorted(x for x in sizes if 0 < x <= limit)
    graphs["max_prefill_cudagraph_capture_tokens"] = limit
    if getattr(native, "max_decode_requests", None) is not None:
        graphs.pop("decode_cudagraph_capture_request_sizes", None)


def adapt_platform(model, opts, platform, policy):
    """Only the engine and its doctor may inspect hardware. Never change TP/DP."""
    if platform is None or platform.is_cuda() is not True:
        return {}
    required = opts["tensor_parallel_size"] * opts["data_parallel_size_local"]
    visible = platform.device_count()
    if required > visible:
        raise ValueError(f"TP × local DP requires {required} CUDA devices, found {visible}")
    attention = opts.get("attention_config")
    supports_fp8 = getattr(platform, "supports_fp8", None)
    if (isinstance(attention, dict) and attention.get("indexer_kv_dtype") == "fp8"
            and callable(supports_fp8) and supports_fp8() is False):
        warn("The CUDA platform reports no native FP8 support. Check the Qwen4 indexer backend "
             "or select --kv-cache-dtype auto to use the runtime defaults.")
    if policy == "auto" and not opts.get("enforce_eager"):
        _platform_graphs(model, opts, platform)
    return {"cuda_devices": visible, "required_devices": required}
