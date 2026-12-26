"""DeepSeek vLLM settings. Speculation requires explicit selection."""

OPTIONS = dict(tokenizer_mode="deepseek_v41", reasoning_parser="deepseek_v41",
               mm_encoder_tp_mode="data")
REASONING = dict(reasoning_start_str="<think>", reasoning_end_str="</think>")
APPEND_RESERVE_TOKENS = 256
DRAFT = dict(method="dspark", num_speculative_tokens=5, draft_sample_method="probabilistic",
             rejection_sample_method="block", enable_adaptive_verification=True)
