"""Reuse Qwen4 processor outputs only for a confirmed, session-local RGB prefix."""

import asyncio
from dataclasses import dataclass, replace

from ..models.base import Prompt
from .feature_refs import References


@dataclass(frozen=True, slots=True)
class Part:
    key: str
    span: object
    data: object


def vision_stride(config):
    """Use the loaded processor geometry. Older configs omit the Qwen4 defaults."""
    def field(obj, name, default=None):
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

    vision = field(field(field(config, "model_config"), "hf_config"), "vision_config")
    patch, merge = field(vision, "patch_size", 16), field(vision, "spatial_merge_size", 2)
    if all(type(n) is int and n > 0 for n in (patch, merge)):
        return patch * merge
    return None


class QwenFeatures:
    """The vision processor runs on new images. vLLM remains the layout authority."""

    @classmethod
    def for_renderer(cls, renderer, pad, salt, rank, config=None):
        cache = getattr(renderer, "mm_processor_cache", None)
        if cache is None:
            return None
        from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
        from vllm.multimodal.inputs import MultiModalKwargsItems

        if isinstance(cache, MultiModalProcessorOnlyCache):
            stride = vision_stride(config)
            if stride:
                return cls(pad, salt, rank, MultiModalKwargsItems, stride)
        return None

    def __init__(self, pad, salt, rank, kwargs_type, stride):
        self.stride = stride
        self.pad, self.salt = pad, salt
        self.kwargs_type = kwargs_type
        self.refs = References(salt, rank)
        self.parts = {}
        self.metadata = {}
        self.requests = 0
        self.stats = {}

    def transport(self):
        return self.refs.transport()

    def _select(self, prompt):
        keys = [image.cache_key(self.salt) for image in prompt.images]
        positions = [i for i, token in enumerate(prompt.ids) if token == self.pad]
        known = {k: self.parts[k] for k in keys[:prompt.reusable_images] if k in self.parts}
        unknown = {}
        for key, pos, frame in zip(keys, positions, prompt.images, strict=True):
            if key not in known:
                if not 0 < pos < len(prompt.ids) - 1:
                    raise ValueError("missing vision delimiters")
                unknown[key] = (prompt.ids[pos - 1:pos + 2], frame)
        return keys, positions, known, unknown

    def _extract(self, raw, images, keys):
        if raw["cache_salt"] != self.salt or raw["type"] != "multimodal":
            raise ValueError("different renderer scope or layout")
        entries = zip(keys, images, raw["mm_hashes"]["image"], raw["mm_placeholders"]["image"],
                      raw["mm_kwargs"]["image"], strict=True)
        parts = {}
        for key, frame, digest, span, data in entries:
            cols, dx = divmod(frame.width, self.stride)
            rows, dy = divmod(frame.height, self.stride)
            if dx or dy:
                raise ValueError("processor resize requires native expansion")
            width = cols * rows
            if (digest != "uuid:" + key or span.length != width or data is None
                    or raw["prompt_token_ids"][span.offset:span.offset + width] != [self.pad] * width):
                raise ValueError("unsupported Qwen image layout")
            parts[key] = Part(digest, span, data)
        return parts

    def _assemble(self, prompt, keys, positions, parts, reference):
        confirmed = self.refs.confirmed()
        ids, spans, hashes, payloads = [], [], [], []
        cursor = 0
        for i, (key, pos) in enumerate(zip(keys, positions, strict=True)):
            part = parts[key]
            ids.extend(prompt.ids[cursor:pos])
            spans.append(replace(part.span, offset=len(ids)))
            ids.extend([self.pad] * part.span.length)
            cursor = pos + 1
            hashes.append(part.key)
            reuse = i < prompt.reusable_images and part.key in confirmed
            payloads.append(None if reuse else part.data)
        ids.extend(prompt.ids[cursor:])
        metadata = self.metadata
        if reference is not None:
            native = reference["mm_placeholders"]["image"]
            if (reference["prompt_token_ids"] != ids or reference["mm_hashes"]["image"] != hashes
                    or [(p.offset, p.length) for p in native] != [(p.offset, p.length) for p in spans]):
                raise ValueError("native expansion differs")
            metadata = {k: v for k, v in reference.items() if k not in {
                "arrival_time", "prompt", "prompt_token_ids", "mm_kwargs", "mm_hashes",
                "mm_placeholders", "multi_modal_data", "multi_modal_uuids",
            }}
        result = dict(metadata, prompt_token_ids=ids, mm_hashes={"image": hashes},
                      mm_placeholders={"image": spans}, mm_kwargs=self.kwargs_type({"image": payloads}))
        return result, metadata, sum(x is None for x in payloads)

    async def render(self, prompt, native):
        reference = None
        self.requests += 1
        try:
            keys, positions, parts, missing = await asyncio.to_thread(self._select, prompt)
            # Keep the daily early and periodic checks against full native expansion.
            if not parts or self.requests in (1, 2, 3, 21, 41):
                reference = await native(prompt)
            if not parts:
                parts = self._extract(reference, prompt.images, keys)
            elif missing:
                ids = tuple(token for group, _ in missing.values() for token in group)
                frames = tuple(frame for _, frame in missing.values())
                short = await native(Prompt(ids, frames))
                parts.update(self._extract(short, frames, missing))
            result, metadata, count = await asyncio.to_thread(
                self._assemble, prompt, keys, positions, parts, reference)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            self.parts.clear()
            self.requests = 0
            self.stats = dict(mode="full", fallback=type(exc).__name__)
            return reference if reference is not None else await native(prompt)
        self.parts, self.metadata = parts, metadata
        self.stats = dict(mode="delta", new=len(missing), references=count, checked=reference is not None)
        return result
