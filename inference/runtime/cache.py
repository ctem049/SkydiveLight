"""Prewarm a candidate without publishing any generated content."""

from time import monotonic_ns

from ..api import Prefilled


async def prime(backend, options, history, prompt, tools, seed) -> Prefilled:
    start = monotonic_ns()
    length, cached = await backend.prefill(prompt, options)
    if type(length) is not int or length < 1:
        raise RuntimeError("unconfirmed prefill")
    ref = history.store(prompt, tools, seed=seed)
    return Prefilled(ref, length, cached, monotonic_ns() - start)
