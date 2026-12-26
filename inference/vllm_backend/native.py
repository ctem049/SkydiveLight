"""vLLM resolves the scheduler class in its own worker process."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .scheduler import Interleave


class StreamingScheduler(Interleave, AsyncScheduler):
    """Opt in per request via the skydivelight backend."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Opening a tokenizer on the first public interruption would stall the scheduler.
        self._boundary_tokenizer = self._tokenizer()
        if self._boundary_tokenizer is None:
            raise RuntimeError("public continuation requires an initialized tokenizer")
