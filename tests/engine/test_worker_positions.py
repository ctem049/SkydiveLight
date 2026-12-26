"""CPU contract for vLLM worker buffers, including slot reuse and preemption."""

from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest import TestCase

from inference.vllm_backend.positions import ImagePositions, TokenRows, install
from .test_scheduler import Position


class Rows:
    def __init__(self):
        self.rows = {}
        self.writes = []

    def stage_write(self, index, start, x):
        self.writes.append((index, start, len(x)))
        row = self.rows.setdefault(index, [])
        assert start <= len(row)
        row[start:] = list(x)


class Tensor(list):
    @property
    def shape(self):
        return len(self), len(self[0])

    def __add__(self, value):
        return Tensor(Tensor(t + value for t in row) for row in self)

    def numpy(self):
        return self


@dataclass
class Image:
    mm_position: Position
    modality: str = "image"


class Qwen4ExpForConditionalGeneration:
    def __init__(self):
        self.computed = []

    def get_mrope_input_positions(self, ids, features):
        self.computed.append(len(ids))
        rows = Tensor([Tensor(), Tensor(), Tensor()])
        cursor = pos = 0
        for f in features:
            offset = f.mm_position.offset
            size = f.mm_position.length
            gap = offset - cursor
            assert gap >= 0 and ids[offset:offset+size] == [7] * size
            for row in rows:
                row.extend(range(pos, pos + gap))
            pos += gap
            for i in range(size):
                rows[0].append(pos)
                rows[1].append(pos + i // 2)
                rows[2].append(pos + i % 2)
            pos += max(2, size // 2)
            cursor = offset + size
        for row in rows:
            row.extend(range(pos, pos + len(ids) - cursor))
        return rows, pos - cursor


class Rope:
    num_dims = 3

    def __init__(self):
        self.prefill_delta = NS(np={})
        self.prefill_positions = Rows()

    def init_prefill_positions(self, idx, model, ids, features, position_delta=None):
        rows, delta = model.get_mrope_input_positions(ids, features)
        for i, row in enumerate(rows):
            self.prefill_positions.stage_write(idx * 3 + i, 0, row)
        self.prefill_delta.np[idx] = delta


class WorkerTests(TestCase):
    def setUp(self):
        self.states = NS(index_to_req_id={3: "skydivelight-live-a"}, prompt_len=NS(np={3: 0}),
                         all_token_ids=Rows())
        self.rope = Rope()
        self.model = Qwen4ExpForConditionalGeneration()
        self.state = NS(rope_state=self.rope, positions_depend_on_encoder=False, model=self.model)
        install(NS(req_states=self.states, model_state=self.state))

    def submit(self, tokens, features, untrusted=0):
        self.states.prompt_len.np[3] = len(tokens) - untrusted
        self.states.all_token_ids.stage_write(3, 0, tokens)
        self.state.rope_state.init_prefill_positions(3, self.model, tokens, features)
        expected = Rope()
        expected.init_prefill_positions(3, Qwen4ExpForConditionalGeneration(), tokens, features)
        self.assertEqual(self.rope.prefill_delta.np, expected.prefill_delta.np)
        self.assertEqual(self.rope.prefill_positions.rows, expected.prefill_positions.rows)
        self.assertEqual(self.states.all_token_ids.rows[3], tokens)

    def test_mixed_frames_text_only_and_slot_reassignment(self):
        self.assertIsInstance(self.state.rope_state, ImagePositions)
        self.assertIsInstance(self.states.all_token_ids, TokenRows)
        first = [3, 7, 7, 7, 7, 8]
        features = [Image(Position(1, 4))]
        self.submit(first, features)
        second = first + [1, 2] + [7] * 6 + [8]
        features.append(Image(Position(8, 6)))
        self.submit(second, features)
        self.submit(second + [1, 2, 3], features)
        self.assertEqual(self.model.computed, [6, 9, 3])
        self.assertEqual(self.states.all_token_ids.writes, [(3, 0, 6), (3, 6, 9), (3, 15, 3)])
        self.assertEqual(features[-1].mm_position.offset, 8)
        self.states.index_to_req_id[3] = "skydivelight-live-b"
        self.submit([42] * 32, [])
        self.assertEqual(self.model.computed[-1], 32)
        self.assertEqual(self.states.all_token_ids.writes[-1], (3, 0, 32))

    def test_partial_output_ordinary_request_and_pruning(self):
        self.submit([1, 2, 3, 4, 5], [], untrusted=2)
        self.submit([1, 2, 3, 6, 6, 6], [])
        self.assertEqual(self.model.computed, [5, 6])
        self.assertEqual(self.states.all_token_ids.writes[-1], (3, 3, 3))
        self.states.index_to_req_id[3] = "ordinary"
        self.submit([8] * 8, [])
        self.submit([9] * 10, [])
        self.assertEqual(self.model.computed[-1], 10)
        self.assertEqual(self.states.all_token_ids.writes[-1], (3, 0, 10))
        state = NS(rope_state=Rope(), positions_depend_on_encoder=True)
        other = NS(index_to_req_id={}, prompt_len=NS(np={}), all_token_ids=Rows())
        install(NS(model_state=state, req_states=other))
        self.assertIsInstance(state.rope_state, Rope)

    def test_optional_hooks_fall_back_independently(self):
        states = NS(index_to_req_id={}, prompt_len=NS(np={}), all_token_ids=Rows())
        rope = NS(num_dims=3)
        state = NS(rope_state=rope, positions_depend_on_encoder=False, model=self.model)
        with self.assertWarnsRegex(UserWarning, "M-RoPE"):
            install(NS(req_states=states, model_state=state), required=False)
        self.assertIs(state.rope_state, rope)
        self.assertIsInstance(states.all_token_ids, TokenRows)
        original = NS()
        states.all_token_ids = original
        with self.assertWarnsRegex(UserWarning, "native token"):
            install(NS(req_states=states), required=False)
        self.assertIs(states.all_token_ids, original)
        with self.assertRaisesRegex(RuntimeError, "worker request state"):
            install(NS(req_states=states))

    def test_long_run_linear_work_instead_of_prefix_replay(self):
        ids, features = [], []
        for i in range(64):
            features.append(Image(Position(len(ids) + 1, 4)))
            ids.extend([i + 200, 7, 7, 7, 7, 1])
            self.submit(ids, features)
        self.assertEqual(sum(self.model.computed), len(ids))
        self.assertEqual(sum(row[2] for row in self.states.all_token_ids.writes), len(ids))
