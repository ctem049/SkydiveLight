"""Per-worker, per-slot reuse. The scheduler keeps the installed prompt immutable.

Decode, speculative or preempted tokens after prompt_len are never trusted here.
The vLLM worker still owns allocation, block tables, execution and eviction.
"""

from dataclasses import replace
from warnings import warn

LIVE_PREFIX = "skydivelight-live-"


class TokenRows:
    """Replace just the staging interface on the worker's token buffer."""

    def __init__(self, states):
        self.owners = states.index_to_req_id
        self.lengths = states.prompt_len
        self.buffer = states.all_token_ids
        self.saved = {}

    def __getattr__(self, name):
        return getattr(self.buffer, name)

    def stage_write(self, index, start, x):
        owner = self.owners.get(index, "")
        prior = self.saved.pop(index, None)
        if start or not owner.startswith(LIVE_PREFIX):
            return self.buffer.stage_write(index, start, x)
        length = int(self.lengths.np[index])
        # RequestState.add_request sets the prompt length before the staged write.
        # Only an append to the same physical request in the same slot can reuse it.
        if not 0 < length <= len(x):
            return self.buffer.stage_write(index, start, x)
        offset = prior[1] if prior and prior[0] == owner and prior[1] < length else 0
        self.buffer.stage_write(index, offset, x[offset:] if offset else x)
        self.saved[index] = owner, length


class ImagePositions:
    """Extend image-only Qwen M-RoPE with its own native per-suffix calculation."""

    def __init__(self, states, rope):
        self.states, self.rope = states, rope
        self.saved = {}

    def __getattr__(self, name):
        return getattr(self.rope, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
        owner = self.states.index_to_req_id.get(req_idx, "")
        previous = self.saved.pop(req_idx, None)
        length = len(prefill_token_ids)
        eligible = (owner.startswith(LIVE_PREFIX) and position_delta is None
                    and length == int(self.states.prompt_len.np[req_idx])
                    and all(f.modality == "image" for f in mm_features))
        if eligible and previous and previous[0] == owner:
            _, offset, delta, count = previous
            if (offset < length and count <= len(mm_features)
                    and (count == len(mm_features) or mm_features[count].mm_position.offset >= offset)):
                suffix = [
                    replace(f, mm_position=replace(f.mm_position, offset=f.mm_position.offset - offset))
                    for f in mm_features[count:]
                ]
                positions, change = model.get_mrope_input_positions(prefill_token_ids[offset:], suffix)
                if tuple(positions.shape) == (self.rope.num_dims, length - offset):
                    positions = positions + (offset + delta)
                    for i in range(self.rope.num_dims):
                        self.rope.prefill_positions.stage_write(
                            self.rope.num_dims * req_idx + i, offset, positions[i].numpy())
                    delta += int(change)
                    self.rope.prefill_delta.np[req_idx] = delta
                    self.saved[req_idx] = owner, length, delta, len(mm_features)
                    return
        self.rope.init_prefill_positions(req_idx, model, prefill_token_ids, mm_features, position_delta)
        if eligible:
            self.saved[req_idx] = owner, length, int(self.rope.prefill_delta.np[req_idx]), len(mm_features)


def install(runner, *, required=True):
    """Check optional worker hooks before replacing any local buffer."""
    states = getattr(runner, "req_states", None)
    model_state = getattr(runner, "model_state", None)
    if not (callable(getattr(getattr(states, "index_to_req_id", None), "get", None))
            and hasattr(getattr(states, "prompt_len", None), "np")
            and callable(getattr(getattr(states, "all_token_ids", None), "stage_write", None))):
        if required:
            raise RuntimeError("incompatible vLLM worker request state")
        warn("Incremental staging unavailable on this worker. Using native token and position writes.")
        return
    rope = getattr(model_state, "rope_state", None)
    model = getattr(model_state, "model", None)
    if (rope is not None and not getattr(model_state, "positions_depend_on_encoder", True)
            and type(model).__name__ == "Qwen4ExpForConditionalGeneration"):
        if (getattr(rope, "num_dims", None) == 3
                and callable(getattr(rope, "init_prefill_positions", None))
                and callable(getattr(model, "get_mrope_input_positions", None))
                and hasattr(getattr(rope, "prefill_delta", None), "np")
                and callable(getattr(getattr(rope, "prefill_positions", None), "stage_write", None))):
            model_state.rope_state = ImagePositions(states, rope)
        else:
            warn("Incremental M-RoPE unavailable. Retaining native positions and incremental token writes.")
    states.all_token_ids = TokenRows(states)
