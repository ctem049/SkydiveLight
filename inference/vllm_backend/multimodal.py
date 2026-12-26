"""Build scoped input payloads without blocking the generation loop."""

import asyncio


def _payload(prompt, salt, refs=()):
    data = dict(prompt_token_ids=list(prompt.ids), cache_salt=salt)
    if prompt.images:
        from PIL import Image

        data["multi_modal_data"] = {"image": [
            None if i in refs else Image.frombytes("RGB", (x.width, x.height), x.pixels)
            for i, x in enumerate(prompt.images)
        ]}
        data["multi_modal_uuids"] = {"image": [x.cache_key(salt) for x in prompt.images]}
    return data


async def render(engine, prompt, revision, salt, state=None, *, stats=None):
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    ip = engine.input_processor
    cache = getattr(ip.renderer, "mm_processor_cache", None)
    refs = set()
    if not revision and cache is not None and state is None:
        # A renderer hit is not a language-model KV hit. Use actual presence only.
        refs = {i for i, image in enumerate(prompt.images[:prompt.reusable_images])
                if cache.is_cached_item("uuid:" + image.cache_key(salt))}

    async def build(source, reuse=()):
        raw = (await asyncio.to_thread(_payload, source, salt, reuse)
               if source.images else _payload(source, salt))
        parsed = parse_model_prompt(ip.model_config, raw)
        # A speculative input can race EOS. Always send its image data.
        result, = await ip.renderer.render_cmpl_async([parsed], skip_mm_cache=revision > 0)
        if result.get("cache_salt") != salt:
            raise RuntimeError("renderer lost the cache scope")
        if source.images:
            expected = ["uuid:" + x.cache_key(salt) for x in source.images]
            if result.get("mm_hashes", {}).get("image") != expected:
                raise RuntimeError("renderer changed image identity or order")
        return result

    usage = {}
    try:
        if state is not None and not revision and prompt.images:
            if state.salt != salt:
                raise RuntimeError("foreign feature cache")
            rendered = await state.render(prompt, build)
            usage.update(state.stats)
        else:
            rendered = await build(prompt, refs)
    except ValueError as exc:
        # A cache entry can be evicted between lookup and render. Retry before admission only.
        if not refs or "Cache miss for " not in str(exc):
            raise
        refs.clear()
        usage["fallback"] = "renderer_eviction"
        rendered = await build(prompt)
    if stats is not None and prompt.images:
        stats.update(mode="cached" if refs else "full", new=len(prompt.images) - len(refs),
                     references=len(refs), images=len(prompt.images))
        stats.update(usage)
        stats["reused"] = len(prompt.images) - stats["new"]
        stats["checked"] = int(bool(usage.get("checked")))
    if prompt.images:
        positions = rendered.get("mm_placeholders", {}).get("image", ())
        if len(positions) != len(prompt.images):
            raise RuntimeError("renderer changed the image count")
        if revision:
            payloads = rendered.get("mm_kwargs", {}).get("image", ())
            if len(payloads) != len(prompt.images) or any(p is None for p in payloads):
                raise RuntimeError("missing uncommitted image data")
    return rendered
