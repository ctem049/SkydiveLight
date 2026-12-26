"""Offline coverage of the CLI, engine doctor, and backend launch decisions."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from deployment.doctor import check, engram_table_bytes
from deployment.engine import options
from inference.ipc.identity import runtime_digest
from inference.models import Model
from inference.vllm_backend.engine import VLLM, prepare_options, runtime_profile
from inference.vllm_backend.tuning import adapt_platform
from skydivelight import cli
from skydivelight.cuda import _runtime, _wheel_toolkit
from tests.engine.test_continuous_stream import PersistentFeed


PREFILL = "prefill_cudagraph_capture_token_sizes"
DECODE = "decode_cudagraph_capture_request_sizes"


def config(*flags, model="qwen", tuning=None):
    with patch("skydivelight.roles.source", return_value={"engine": {"tuning": tuning or {}}}):
        return cli.config(cli.parser().parse_args(["serve", ".", "--model", model, "--print-config", *flags]))


def plan(cfg, platform=None):
    engine = options(cfg)
    settings = engine["options"].copy()
    settings.pop("sampling")
    opts, _ = prepare_options(engine["model"], engine["weights"], **settings)
    adapt_platform(engine["model"], opts, platform, settings.get("graph_policy", "vllm"))
    return opts


class CUDA:
    def __init__(self, devices=4, limit=None):
        self.visible, self.limit = devices, limit

    def is_cuda(self):
        return True

    def device_count(self):
        return self.visible

    def get_cudagraph_capture_defaults(self, cfg):
        return NS(max_prefill_tokens=self.limit, legacy_max_tokens=512,
                  max_decode_requests=cfg.scheduler_config.max_num_seqs)

    def get_prefill_cudagraph_capture_grid(self, limit, dense):
        assert not dense and limit <= self.limit
        return [1, 2, 4, *range(256, limit + 1, 256)]

    def get_device_total_memory(self, index):
        return (index + 1) << 30


class Tuning(unittest.IsolatedAsyncioTestCase):
    def test_default_sizes_and_bounded_budgets(self):
        graphs = plan(config(), CUDA())["compilation_config"]
        sizes = [1, 2, 4, *range(8, 257, 8), 272, 288, 304, 320, 416, 640, 768, 896,
                 1024, 1088, 1152, 1280, 1536, 1792, 2176, 2432, 2944, 3328]
        self.assertEqual(graphs[PREFILL], sizes)
        self.assertEqual(graphs[DECODE], [1, *range(2, 41, 2)])
        for seq in (1, 7, 39, 40, 41, 128):
            for batch, context in ((2048, 8192), (8192, 2013), (8192, 8192)):
                cfg = config("--max-num-seqs", str(seq), "--max-num-batched-tokens", str(batch),
                             "--max-model-len", str(context))
                graphs = plan(cfg, CUDA())["compilation_config"]
                end = min(3328, batch, context)
                self.assertEqual(graphs[PREFILL], [s for s in sizes if s < end] + [end])
                self.assertEqual(graphs["max_prefill_cudagraph_capture_tokens"], end)
                if seq <= 40:
                    self.assertEqual(graphs[DECODE][-1], seq)
                    self.assertEqual(sorted(set(graphs[DECODE])), graphs[DECODE])
                else:
                    self.assertNotIn(DECODE, graphs)

    def test_platform_extension_native_and_custom_graphs(self):
        cuda = CUDA(limit=8192)
        self.assertEqual(plan(config("--graph-policy", "desktop"), cuda), plan(config(), CUDA()))
        for batch in (1024, 2048, 4095, 8192, 16384):
            graphs = plan(config("--max-num-batched-tokens", str(batch)), cuda)["compilation_config"]
            limit = min(8192, batch)
            self.assertEqual(graphs[PREFILL][-1], limit)
            self.assertEqual(graphs["max_prefill_cudagraph_capture_tokens"], limit)
            self.assertTrue({size for size in (1088, 1152, 2432) if size <= limit} <= set(graphs[PREFILL]))
            self.assertNotIn(DECODE, graphs)
        for cfg in (config("--graph-policy", "vllm"), config("--preset", "simple"),
                    config("--enforce-eager"), config(model="deepseek")):
            self.assertNotIn("compilation_config", plan(cfg, cuda))
        self.assertNotIn("compilation_config", plan(config(), CUDA(limit=0)))
        custom = {PREFILL: [8, 128]}
        self.assertEqual(plan(config(tuning={"compilation_config": custom}), cuda)["compilation_config"], custom)
        with self.assertRaisesRegex(ValueError, "compilation_config"):
            plan(config("--graph-policy", "auto", tuning={"compilation_config": custom}), cuda)

    def test_deepseek_extends_prefill_only(self):
        native = plan(config("--graph-policy", "vllm", model="deepseek"), CUDA())
        actual = plan(config(model="deepseek"), CUDA())
        graphs = actual.pop("compilation_config")
        self.assertEqual(actual, native)
        self.assertNotIn(DECODE, graphs)
        self.assertEqual(graphs[PREFILL], [1, 2, 4, 6, 8, 12, *range(16, 257, 8), *range(272, 513, 16),
                                           640, 768, 896, 1024, 1088, 1152, 1280, 1536, 1792, 2048])
        self.assertEqual(graphs["max_prefill_cudagraph_capture_tokens"], 2048)
        for limits in ((640, 8192), (2048, 1024), (3072, 4096)):
            batch, context = map(str, limits)
            cfg = config("--max-num-batched-tokens", batch, "--max-model-len", context,
                         "--draft-tokens", "3", model="deepseek")
            grid = plan(cfg, CUDA())["compilation_config"][PREFILL]
            self.assertEqual(grid[-1], min(*limits, 2048))
            self.assertEqual(grid, sorted(set(grid)))
            self.assertNotIn(6, grid)
            self.assertNotIn(12, grid)

    def test_deepseek_keeps_platform_and_operator_overrides(self):
        for limit in (0, 1024, 8192):
            self.assertNotIn("compilation_config", plan(config(model="deepseek"), CUDA(limit=limit)))
        for args in (("--preset", "simple"), ("--enforce-eager",), ("--graph-policy", "vllm"),
                     ("--max-num-batched-tokens", "512")):
            self.assertNotIn("compilation_config", plan(config(*args, model="deepseek"), CUDA()))
        custom = {PREFILL: [1, 64, 128]}
        cfg = config(model="deepseek", tuning={"compilation_config": custom})
        self.assertEqual(plan(cfg, CUDA())["compilation_config"], custom)
        manual = config("--graph-policy", "desktop", model="deepseek")
        self.assertEqual(plan(manual, CUDA(limit=8192)), plan(config(model="deepseek"), CUDA()))
        missing = CUDA()
        missing.get_cudagraph_capture_defaults = None
        self.assertNotIn("compilation_config", plan(config(model="deepseek"), missing))
        wider = CUDA()
        wider.get_cudagraph_capture_defaults = lambda cfg: NS(legacy_max_tokens=1024)
        self.assertNotIn("compilation_config", plan(config(model="deepseek"), wider))

    def test_manual_and_derived_kv_settings(self):
        source = {"attention_config": {"backend": "CUSTOM"}}
        cfg = config("--preset", "simple", "--kv-cache-dtype", "nvfp4", tuning=source.copy())
        expected = {"backend": "CUSTOM", "indexer_kv_dtype": "fp8"}
        self.assertEqual(plan(cfg)["attention_config"], expected)
        self.assertEqual(source["attention_config"], {"backend": "CUSTOM"})
        opts, _ = prepare_options(Model.QWEN, Path.cwd(), tuning={**source, "kv_cache_dtype": "nvfp4"})
        self.assertEqual(opts["attention_config"], expected)
        self.assertEqual(opts["prefix_match_unit"], 64)
        override = {"attention_config": {"indexer_kv_dtype": "auto"}, "prefix_match_unit": 32}
        opts = plan(config(tuning=override))
        self.assertEqual(opts["attention_config"]["indexer_kv_dtype"], "auto")
        self.assertEqual(opts["prefix_match_unit"], 32)
        self.assertNotIn("attention_config", plan(config("--kv-cache-dtype", "auto")))
        with self.assertRaisesRegex(ValueError, "Qwen4"):
            prepare_options(Model.DEEPSEEK, Path.cwd(), tuning={"kv_cache_dtype": "nvfp4"})
        cuda = CUDA()
        cuda.supports_fp8 = lambda: False
        with self.assertWarnsRegex(UserWarning, "FP8"):
            self.assertEqual(plan(config(), cuda)["kv_cache_dtype"], "nvfp4")

    def test_budget_and_local_ranks(self):
        self.assertEqual(plan(config("--max-num-batched-tokens", "32"))["max_num_seqs"], 32)
        for bad in (dict(max_num_seqs=True), dict(max_num_batched_tokens=-1),
                    dict(max_num_seqs=8, max_num_batched_tokens=7),
                    dict(gpu_memory_utilization=1.1), dict(gpu_memory_utilization=float("nan"))):
            with self.assertRaises(ValueError):
                config(tuning=bad)
        cfg = config("--tp", "2", "--dp", "2")
        with self.assertRaisesRegex(ValueError, "requires 4"):
            plan(cfg, CUDA(3))
        loaded = plan(cfg, CUDA(4))
        self.assertEqual((loaded["tensor_parallel_size"], loaded["data_parallel_size_local"]), (2, 2))
        with self.assertRaisesRegex(ValueError, "requires 4"):
            plan(config(model="deepseek"), CUDA(2))

    async def test_doctor_uses_launch_plan_and_exposes_resources(self):
        with patch("inference.vllm_backend.compatibility.check_runtime", return_value=CUDA(limit=8192)):
            cfg = config("--tp", "2")
            report = await check("engine", cfg)
            self.assertEqual(report["graph_plan"], plan(cfg, CUDA(limit=8192))["compilation_config"])
            self.assertEqual(report["vram_bytes"], [1 << 30, 2 << 30])
            self.assertEqual(report["required_devices"], 2)
            ds = await check("engine", config(model="deepseek"))
            self.assertTrue(ds["engram_cpu_offload"])
            self.assertIsNone(ds["graph_plan"])

    async def test_engine_applies_same_plan_before_loading_weights(self):
        for name in ("qwen", "deepseek"):
            cfg = config(model=name)
            engine = options(cfg)
            settings = engine["options"].copy()
            settings.pop("sampling")
            feed = PersistentFeed(engine["model"])
            feed.check_health, feed.shutdown = AsyncMock(), Mock()
            create = Mock(return_value=feed)
            cuda = CUDA(limit=8192)
            with patch("inference.vllm_backend.engine.check_runtime", return_value=cuda), patch.dict(
                sys.modules, {"vllm.config.reasoning": NS(ReasoningConfig=NS),
                              "vllm.engine.arg_utils": NS(AsyncEngineArgs=NS),
                              "vllm.v1.engine.async_llm": NS(AsyncLLM=NS(from_engine_args=create))}):
                backend = await VLLM.load(engine["model"], Path.cwd(), version="test", **settings)
                self.addCleanup(backend.close)
                actual = vars(create.call_args.args[0])
                self.assertEqual(actual.get("compilation_config"), plan(cfg, cuda).get("compilation_config"))
                for key in ("stream_say", "stream_type", "stream_actions", "append_while_thinking"):
                    self.assertTrue(getattr(backend.capabilities, key))
                cuda.visible = 0
                with self.assertRaisesRegex(ValueError, "CUDA devices"):
                    await VLLM.load(engine["model"], Path.cwd(), version="test", **settings)
                self.assertEqual(create.call_count, 1)

    def test_engram_estimate_counts_all_tables_once(self):
        with TemporaryDirectory() as folder:
            weights = Path(folder)
            meta = dict(engram_layer_ids=[1, 14], engram_num_embeddings=[1000, 1500], engram_head_dim=256)
            for quant, size in (("fp8", 660000), ("mxfp4", 340000), ("custom", None)):
                cfg = dict(text_config=meta, quantization_config=dict(engram_embed_quant=quant))
                (weights / "config.json").write_text(json.dumps(cfg))
                self.assertEqual(engram_table_bytes(weights), size)
            (weights / "config.json").write_text("{}")
            self.assertIsNone(engram_table_bytes(weights))

    def test_multiple_toolkits_use_the_torch_runtime(self):
        with TemporaryDirectory() as folder:
            site = Path(folder) / "lib/python3.12/site-packages"
            for major in (12, 13):
                for name in ("bin/nvcc", "include/cuda_runtime.h", f"lib/libcudart.so.{major}"):
                    path = site / f"nvidia/cu{major}" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            self.assertIsNone(_wheel_toolkit(Path(folder)))
            (site / "torch").mkdir()
            (site / "torch/version.py").write_text("cuda: str = '12.8'")
            self.assertEqual(_wheel_toolkit(Path(folder)), site / "nvidia/cu12")

    def test_single_cuda_runtime_major_per_toolkit(self):
        with TemporaryDirectory() as tmp:
            for major in (12, 13, 14):
                root = Path(tmp) / f"cu{major}"
                lib = root / "lib64"
                lib.mkdir(parents=True)
                (lib / "libcudart.so.11").touch()
                self.assertIsNone(_runtime(root))
                chosen = lib / f"libcudart.so.{major}.0"
                chosen.touch()
                self.assertEqual(_runtime(root), chosen.resolve())
            root = Path(tmp) / "toolkit"
            (root / "lib").mkdir(parents=True)
            for major in (12, 13):
                (root / f"lib/libcudart.so.{major}").touch()
            self.assertIsNone(_runtime(root))

    def test_profile_tracks_applied_limits(self):
        opts = plan(config())
        cfg = NS(scheduler_config=NS(max_num_batched_tokens=3072, max_num_seqs=32),
                 attention_config=NS(indexer_kv_dtype="fp8"),
                 compilation_config=NS(**{PREFILL: [1, 64], DECODE: [1, 4]}))
        profile = runtime_profile(Path.cwd(), opts, NS(vllm_config=cfg))
        self.assertEqual(profile["batch_tokens"], 3072)
        self.assertEqual(profile["max_seqs"], 32)
        self.assertEqual(profile["indexer_kv"], "fp8")
        self.assertEqual(profile["prefill_sizes"], [1, 64])
        self.assertNotEqual(runtime_digest(profile), runtime_digest({**profile, "decode_sizes": [1]}))
