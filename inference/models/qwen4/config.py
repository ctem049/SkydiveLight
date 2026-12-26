"""Qwen4 vLLM settings. Speculation requires explicit selection."""

OPTIONS = dict(reasoning_parser="qwen4")
REASONING = None
DRAFT = dict(method="mtp", num_speculative_tokens=3, index_share_for_mtp_iteration=True)
