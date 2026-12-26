"""A speculative image has no text, revision, history, tool or execution authority."""

import asyncio
from dataclasses import dataclass, replace
from time import monotonic_ns

from .multimodal import render


@dataclass(frozen=True, slots=True)
class ImagePart:
    key: str
    raw: dict
    tokens: tuple
    offset: int
    elapsed_ns: int

    @classmethod
    def extract(cls, prompt, raw, pad, started):
        # Keep native delimiters, including special tokens around the placeholder.
        index = prompt.ids.index(pad)
        ids = raw["prompt_token_ids"]
        end = len(ids) - (len(prompt.ids) - index - 1)
        span, = raw["mm_placeholders"]["image"]
        digest, = raw["mm_hashes"]["image"]
        if (raw.get("type") != "multimodal" or prompt.ids.count(pad) != 1
                or tuple(ids[:index]) != prompt.ids[:index]
                or tuple(ids[end:]) != prompt.ids[index+1:]
                or not index <= span.offset < span.offset + span.length <= end):
            raise ValueError("image expansion is not local")
        return cls(digest, raw, tuple(ids[index:end]), span.offset - index,
                   monotonic_ns() - started)

    def splice(self, prompt, pad):
        index = prompt.ids.index(pad)
        if prompt.ids.count(pad) != 1:
            raise ValueError("ambiguous image")
        span, = self.raw["mm_placeholders"]["image"]
        return dict(type="multimodal", cache_salt=self.raw["cache_salt"],
                    prompt_token_ids=[*prompt.ids[:index], *self.tokens, *prompt.ids[index+1:]],
                    mm_kwargs=self.raw["mm_kwargs"], mm_hashes=self.raw["mm_hashes"],
                    mm_placeholders={"image": [replace(span, offset=index + self.offset)]})


class Preview:
    """One worker and at most one reusable result. Never wait for a speculative hit."""

    def __init__(self, backend):
        self.backend = backend
        self._job = self._part = None
        self._encoder = False
        self._failure = None

    def offer(self, image, opts):
        if self.backend.vision_prefetch == "off" or self._job and not self._job.done():
            return False
        self._part = self._failure = None
        self._encoder = False
        self._job = asyncio.create_task(self._prepare(image, opts))
        return True

    async def _prepare(self, image, opts):
        try:
            start = monotonic_ns()
            template = self.backend.template
            prompt = await asyncio.to_thread(
                template.initial, [{"role": "user", "content": [{"type": "image"}]}], (image,))
            raw = await render(self.backend.engine, prompt, 1, opts.salt)
            self._part = ImagePart.extract(prompt, raw, template.pad, start)
            if self.backend.vision_prefetch == "encoder":
                # Same rank and image UUID. vLLM may evict the idle encoder entry.
                data = self._part.splice(prompt, template.pad)
                await self.backend.probe(data, opts)
                self._encoder = True
        except Exception as exc:
            self._failure = type(exc).__name__

    def take(self, prompt, opts, stats):
        if len(prompt.images) != 1:
            return None
        if self._failure:
            stats["prefetch_error"] = self._failure
        part, self._part = self._part, None
        if part is None:
            return None
        if part.raw["cache_salt"] != opts.salt or part.key != "uuid:" + prompt.images[0].cache_key(opts.salt):
            stats["prefetch_miss"] = "changed"
            return None
        try:
            result = part.splice(prompt, self.backend.template.pad)
        except (TypeError, ValueError, AttributeError):
            return None
        stats.update(mode="prepared", images=1, new=0, reused=1, references=0, checked=0,
                     preprocessed_ns=part.elapsed_ns, encoder_probe_done=int(self._encoder))
        return result

    async def close(self):
        if self._job is not None:
            self._job.cancel()
            await asyncio.gather(self._job, return_exceptions=True)
        self._part = self._job = None
        self._failure = None
        self._encoder = False
