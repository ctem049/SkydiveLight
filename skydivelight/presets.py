"""Fill only omitted vision and Harness settings after applying explicit overrides."""

from .settings import defaults


DAILY_CONTEXT = 1 << 20
SIMPLE_CONTEXT = 1 << 17


def daily(args):
    return args.preset != "simple"


def engine_defaults(adapter, opts, args):
    """Derive dependent defaults from the effective, model-specific values."""
    use_daily = daily(args)
    defaults(opts, tp=4 if adapter == "deepseek" else 1, ranks=1,
             max_model_len=DAILY_CONTEXT if use_daily else SIMPLE_CONTEXT)
    tuning = opts.setdefault("tuning", {})
    if adapter == "deepseek":
        tuning.setdefault("engram_config", {"cpu_offload": True})
    from inference.models import CONFIGS, Model
    draft = CONFIGS[Model[adapter.upper()]].DRAFT
    disabled = opts.get("speculative") == "off"
    if use_daily:
        if not disabled:
            defaults(opts, speculative=draft["method"], draft_tokens=draft["num_speculative_tokens"])
            defaults(tuning, per_request_spec_decode_metrics="summary")
        sequences = 128 if adapter == "deepseek" else 40
        batch = tuning.get("max_num_batched_tokens")
        if type(batch) is int:
            sequences = min(sequences, batch)
        defaults(tuning, max_num_seqs=sequences)
        if adapter == "qwen":
            defaults(tuning, gpu_memory_utilization=0.91,
                     max_num_batched_tokens=8192, kv_cache_dtype="nvfp4",
                     enable_flashinfer_autotune=False)
        if "compilation_config" not in tuning:
            defaults(opts, graph_policy="auto")
    else:
        defaults(tuning, gpu_memory_utilization=0.90)
    if disabled:
        if args.draft_tokens is not None or (args.speculative is None and "draft_tokens" in opts):
            raise ValueError("--draft-tokens requires speculation")
        opts.pop("speculative", None)
        opts.pop("draft_tokens", None)
        tuning.pop("per_request_spec_decode_metrics", None)
    if opts.get("speculative") not in (None, draft["method"]):
        raise ValueError("unsupported model and speculative method combination")
    from inference.vllm_backend.tuning import normalize
    opts["tuning"] = normalize(Model[adapter.upper()], tuning)
