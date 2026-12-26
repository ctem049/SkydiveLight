"""One bounded native stream per Session, one independent public reader per turn."""

import asyncio
from dataclasses import replace

from .engine import sample_from
from .multimodal import render
from .positions import LIVE_PREFIX
from .preview import Preview


async def _inputs(queue):
    # AsyncLLM owns this iterator. Never close it at a logical turn boundary.
    while True:
        item = await queue.get()
        if isinstance(item, Exception):
            raise item
        yield item


class Continuous:
    def __init__(self, backend):
        self.backend = backend
        self.preview = Preview(backend)
        self._native = self._expiry = self._retiring = None
        self._parked = False
        self._context = self._turn = 0

    def prepare_image(self, image, opts):
        return self.preview.offer(image, opts)

    def claim(self):
        if not self._parked:
            return False
        self._expiry.cancel()
        self._parked = False
        self._turn += 1
        return True

    def _expire(self):
        self._parked = False
        self._retiring = asyncio.create_task(self._detach())

    async def _detach(self):
        await self.preview.close()
        native, self._native = self._native, None
        self._context = self._turn = 0
        self._queue = None
        if native is not None:
            await native.aclose()

    async def close(self):
        if self._expiry is not None:
            self._expiry.cancel()
        self._parked = False
        if self._retiring is not None:
            await self._retiring
            self._retiring = None
        await self._detach()

    async def generate(self, prompts, request_id, opts):
        from vllm.engine.protocol import StreamingInput

        backend = self.backend
        if self._native is None:
            self._key = LIVE_PREFIX + request_id
            self._queue = asyncio.Queue(maxsize=2)
        lengths, vision = {}, {}
        turn = self._turn
        base = self._context

        async def submit(revision, prompt, receipt):
            stats = {}
            data = self.preview.take(prompt, opts, stats) if turn or revision else None
            if data is None:
                # A new logical turn on a live stream is a native suffix too. Do not
                # let the renderer elide tensors before scheduler acceptance.
                data = await render(backend.engine, prompt, revision or turn, opts.salt,
                                    opts.render_state, stats=stats)
            if receipt is not None and receipt.progress.status != "queued":
                return
            params = backend._sampling(
                opts, self._key, revision, receipt.deadline_ns if receipt else None,
                continuous=True, logical_turn=turn, resume_after=base if turn and not revision else None)
            size = len(data["prompt_token_ids"])
            lengths[revision] = size
            if prompt.images:
                stats.update(native_turn=turn, prefix_tokens=base if not revision else 0,
                             submitted_tokens=size)
                vision[revision] = tuple(stats.items())
            if receipt is not None:
                receipt.sent()
            self._queue.put_nowait(StreamingInput(prompt=data, sampling_params=params))
            return params

        async def updates():
            try:
                async for item in prompts:
                    await submit(*item)
            except Exception as exc:
                # Propagate through AsyncLLM's input error path even during prefill.
                await self._queue.put(exc)

        writer = None
        keep = False
        try:
            params = await submit(*await anext(prompts))
            if self._native is None:
                self._native = backend.engine.generate(
                    _inputs(self._queue), params, self._key, data_parallel_rank=opts.rank)
            writer = asyncio.create_task(updates())
            revision = 0
            async for output in self._native:
                if output.request_id != self._key or len(output.outputs) != 1:
                    raise RuntimeError("unexpected native stream identity or choice count")
                part = sample_from(output.outputs[0])
                n = lengths.pop(revision, None)
                if n is not None:
                    self._context += n
                    if revision == 0:
                        n += base  # Total context for compaction, not a KV hit assertion.
                self._context += len(part.token_ids)
                part = replace(part, input_tokens=n, vision=vision.pop(revision, ()),
                               cached_tokens=getattr(output, "num_cached_tokens", None))
                if part.next_revision is not None:
                    revision = part.next_revision
                    if revision not in lengths:
                        raise RuntimeError("native continuation without a submitted revision")
                    lengths[revision] += part.edit.shift + len(part.edit.notice)
                elif part.finish_reason:
                    # A sent but uncommitted suffix can be queued in vLLM's *output*
                    # processor even if the scheduler rejected it. Never reuse that pair.
                    keep = (part.finish_reason == "stop" and not output.finished and not lengths
                            and not writer.done() and self._queue.empty()
                            and part.token_ids[-1:] == (backend.template.eos,))
                    yield part
                    return
                yield part
            raise RuntimeError("native stream ended before logical stop")
        finally:
            if writer is not None:
                writer.cancel()
                await asyncio.gather(writer, return_exceptions=True)
            await prompts.aclose()
            if keep:
                self._parked = True
                self._expiry = asyncio.get_running_loop().call_later(backend.idle_s, self._expire)
            else:
                await self.close()
