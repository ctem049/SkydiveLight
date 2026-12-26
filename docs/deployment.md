# Deploying skydivelight

[English](deployment.md) · [简体中文](deployment.zh-CN.md) · [Quick start](../README.md#quick-start)

If someone already hosts the service, go straight to [the client](#client). The recommended deployment runs two independent inference instances, one for live interaction and one for async compaction. Both can run on separate GPU groups on the same machine. Check the connection and speech in view-only mode before enabling input.

## What connects to what

```text
Windows / macOS / X11
  ├── TCP 7443 control and signaling ──► Harness ──► foreground inference 9000
  └── WebRTC media ────────────────────►    │    ├──► background inference 9001
                                           │    └──► ASR service 9100
                                           └── local Codex CLI
```

Set `SERVER_IP` to the **Harness address** reachable from the client. Use `127.0.0.1` when both processes run on the same machine. The Harness sends observations to the inference engine and streams audio to the ASR service.

The Harness listens on loopback by default. Use `--host SERVER_IP` to bind to another interface. Signaling uses TCP 7443. WebRTC uses a separate media path with UDP ports 50000–50100 by default.

<a id="install"></a>

## 1. Prepare the environment

Use one revision across the hosts and work from the repository root. On Linux x86-64 use Python 3.11+ with venv (3.12 recommended). You can run the installer with an existing Conda interpreter. It still isolates roles by default. On Ubuntu 24.04 run `sudo apt-get update && sudo apt-get install -y python3.12-venv ca-certificates`. The inference host also needs GPU-enabled Docker, Buildx and NVIDIA Container Toolkit.

**Check before installation.** Run the first check on the inference host and the second on the speech host. For Qwen4 replace `deepseek` with `qwen`. Add `--shared` for one instance or `--weights DIR` for existing weights.

```bash
python3.12 sky.py doctor server --preflight --model deepseek
python3.12 sky.py doctor asr --preflight
```

Preflight reports free storage, visible GPUs and free VRAM. Resolve each `FAIL` and rerun. Review warnings such as a skipped container GPU check when the engine image is missing. Repeat it after installation. For a native vLLM install, pass `--native-engine` to the server check to skip Docker. Ask the host administrator to fix driver mismatches.

<a id="linux-native"></a>

### Install the Harness separately

Only the foreground and background vision engines use Docker. The Harness, ASR and clients use separate Python environments. With remote inference, the Harness host needs no local GPU, Docker, npm or compiler. Skip these commands if you already installed `server`.

```bash
python3.12 sky.py doctor harness --preflight
python3.12 sky.py install harness
```

- **Codex CLI** comes directly from the official Linux 0.150.1 platform package on the npm registry. Python verifies SHA-512 before extracting the executable, checks its version and runs isolated protocol tests. No Node.js installation is needed. Existing binaries still undergo version and protocol checks.
- **RTC** defaults to a prebuilt libdatachannel v0.25.0 on Linux x86-64. Provide glibc 2.34+, OpenSSL 3 and libgcc_s. The installer verifies the ZIP by SHA-256 and checks the library symbols. Linux X11 clients use this library without downloading Codex.
- **Private repository** access requires a member account. Use [GitHub CLI](https://cli.github.com/) with `gh auth login` or download `libdatachannel-0.25.0-linux-x86_64.zip` from the [component release](https://github.com/taintaintainu/skydivelight/releases/tag/native-linux-x64-rtc-0.25.0-767b0e8de69e) into `dist/native-linux-x64-rtc-0.25.0-767b0e8de69e/` at the repository root. The bundled source installer already includes this file. Codex and Python packages still require network access.
- **Local RTC compilation** is available with `--host-build` on both the preflight and install commands. This only affects missing RTC binaries. Use a fresh `SKYDIVELIGHT_HOME` for a separate rebuild. Other Linux architectures use a source build and still require a supported platform and dependencies. On Ubuntu install the tools with the following command.

```bash
sudo apt-get update && sudo apt-get install -y cmake build-essential libssl-dev pkg-config ca-certificates
```

### Choose one installation method

An initial launch may download build artifacts and compile kernels. The daily container discards temporary caches on exit. Verify the artifacts in the target image before deploying offline. DeepSeek also needs host RAM for Engram, allocated independently for each instance.

**Recommended daily image.** Run these commands on a Linux x86-64 host with Docker and NVIDIA Container Toolkit configured for GPU access. The installer builds the vision engine from the [official Qwen4 image](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4), preserving its vLLM installation for both Qwen4 and DeepSeek. The Harness, downloader and optional speech service run in separate environments on the host.

The commands below install everything on one host. For a separate ASR machine omit `--with-asr` on the inference host. Use the same checkout on the speech host, run `python3.12 sky.py install asr` there and download speech weights there.

```bash
python3.12 sky.py install server --with-asr --dry-run --daily-image
python3.12 sky.py install server --with-asr --daily-image
```

`--daily-image` selects `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` and expects `0.1.dev26393+gf247de72b`. Pass it to installation, both vision engines and the Harness. For just the image and downloader use `python3.12 sky.py install engine --daily-image`. On a separate Harness host install just the Harness. Its `--daily-image` flag selects the expected vLLM version for the handshake. It never calls Docker. The launcher uses the current user, host networking and a read-only model mount. Rebuild after source changes so the engine and Harness use the same code.

**Native Python installation.** Omit `--daily-image` from installation, both vision roles and the Harness to use the separate `0.36.0rc1.dev694+g63e71198a` wheel. This is a different build. Mixing the two breaks the handshake. Do not relabel an installed version. Both installation paths support omitting `--with-asr` for vision only. The host installation defaults to `~/.skydivelight`. Set the same `SKYDIVELIGHT_HOME` in every terminal to relocate it.

**Existing Conda, venv or uv environments** can use `--current`. It installs into the invoking interpreter and runs `pip check`. Use a dedicated environment with pip available. For uv, `uv venv --seed --python 3.12` creates one. Here are three independent installs in existing Conda environments.

```bash
conda run -n vision python sky.py install engine --current
conda run -n speech python sky.py install asr --current
conda run -n desktop python sky.py install harness --current
```

If the vision engine runs in Conda, omit `--daily-image` on both sides. If only the Harness runs in Conda and connects to the daily engine image, keep `--daily-image` on the Harness. For the remaining commands replace `python3.12 sky.py` with `skydivelight` or `python -m skydivelight` in the corresponding environment. For example, use `conda run --no-capture-output -n desktop skydivelight harness --host SERVER_IP`. The `sky.py` launcher always selects managed environments. Add `--dry-run` to the install command to check the target interpreter.

The native vision installation uses the repository's pinned vLLM wheel and scheduler. Speech uses `vllm[audio]==0.35.0` by default. Keep them separate. The installer stops if the active environment already has a conflicting vLLM version. To reuse an independently verified build, run `python sky.py install engine --current --use-installed-vllm`. The scheduler contract checks still run. Pass the same `--engine-version` to both inference and the Harness using the value from `python -c "import vllm; print(vllm.__version__)"` in the vision environment.

### Custom inference image

The root Dockerfile builds the inference engine only. Set `ENGINE_IMAGE` to a compatible vLLM base image. This example uses host networking and the same Linux user as the Harness. Omit `--daily-image` inside the container.

```bash
docker build --target engine --build-arg ENGINE_IMAGE="$ENGINE_IMAGE" -t sky-engine .
docker run --rm --gpus '"device=0"' --network host --user "$(id -u):$(id -g)" -e HOME=/state -v "$HOME/.skydivelight:/state/.skydivelight" -v "$PWD/models:/models:ro" --entrypoint skydivelight sky-engine serve /models/qwen --trust-local-tokenizer
```

Give the container user write access to state and caches. Size shared memory for the workload.

## 2. Prepare weights

The recommended [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) deployment uses two TP 4 instances with four H200 GPUs each. [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses two TP 1 instances on two H200 GPUs. A [single instance](#memory) halves the inference GPU count. ASR requires an additional GPU or an existing ASR service.

**Quantized models** can reduce VRAM requirements. Verify runtime compatibility and evaluate inference speed, screen understanding and action accuracy on representative tasks before deployment.

Pass existing directories directly to the launch commands. If you need weights, download one vision model and optionally ASR. Each alias pins a repository revision. Use `--dry-run` to inspect it. The downloader uses the normal Hugging Face access configuration.

```bash
python3.12 sky.py download deepseek --output-dir ./models/deepseek
python3.12 sky.py download qwen --output-dir ./models/qwen
python3.12 sky.py download asr --output-dir ./models/asr
```

The default speech model is Qwen3-ASR-0.6B. Omit `--output-dir` to use the Hub cache and print the snapshot path. Use `--offline` for cached files. Other repositories require `--revision`. Downloading weights does not establish model compatibility. Keep revisions in separate directories.

<a id="vram"></a>

### VRAM budgets for the 1M and 128K presets

#### GPU sizing with async compaction

These budgets cover vision inference and compaction for one active desktop session. ASR uses a separate GPU. DeepSeek also uses host RAM for Engram. Check that each GPU can fit its shard.

| Model and background placement | Vision GPUs | 1M estimate per GPU | 1M suggested total | 128K estimate per GPU | 128K suggested total |
|---|---:|---:|---:|---:|---:|
| **DeepSeek, separate (Quick Start)** | 8 | 101.69 | **960** (8 × 120) | 100.13 | **960** (8 × 120) |
| DeepSeek, shared | 4 | 103.59 | 512 (4 × 128) | 100.47 | 480 (4 × 120) |
| **Qwen4, separate (Quick Start)** | 2 | 79.71 | **192** (2 × 96) | 72.36 | **176** (2 × 88) |
| Qwen4, shared | 1 | 86.74 | 104 | 75.23 | 96 |

All sizes are in GiB. Divide the per-GPU estimate by 0.85, round up to the next multiple of 8 GiB, then multiply by the GPU count. This leaves at least 15% of capacity for prefill fluctuations, delayed session cleanup and fragmentation. This planning margin leaves `gpu_memory_utilization` unchanged. vLLM can preallocate a larger cache pool, so monitoring may show higher usage.

- **Shared instance.** Count weights, peak activations and graphs once. While the foreground keeps running, the background summarizes history, prepares the next session and catches up on new input. Budget KV for two full-length requests without assuming prefix reuse. At the 384K or 48K trigger the two sessions will typically be shorter. For DeepSeek at 1M, `91.11 + 3.31 + 5.37 + 2 × 1.90 = 103.59` per GPU. Plan for 128 GiB per GPU.
- **Separate instances.** The background takes over after handoff. Each group must fit a full instance and KV for a full-length request. For Qwen4 at 1M, each GPU needs an estimated `68.83 + 1.45 + 2.40 + 7.03 = 79.71`. Plan for 96 GiB per GPU, or 192 GiB total.
- **Compaction disabled.** Use the per-GPU estimate in the separate row and count only the foreground group. For concurrent desktops, include simultaneous requests and overlapping compactions and test at the intended load.

#### Single-instance costs from startup logs

The following figures assume one full-length request including image tokens. All sizes are in GiB. The `weights + non-torch` figure includes the model weights. Add the four per-GPU components and multiply by the TP degree. DeepSeek at 128K is an extrapolation.

| Model | Profile | Weights and non-Torch overhead | Peak activations | CUDA Graph | KV per request | Estimated per GPU | Estimated total |
|---|---|---:|---:|---:|---:|---:|---:|
| DeepSeek, TP 4 | 1M, DSpark 5 | 91.11 | 3.31 | 5.37 | 1.90 | 101.7 | 406.8 |
| DeepSeek, TP 4 | 128K, extrapolated | 91.11 | 3.31 | 5.37 | 0.34 | 100.1 | 400.5 |
| Qwen4, TP 1 | 1M, NVFP4 KV + MTP 3 | 68.83 | 1.45 | 2.40 | 7.03 | 79.7 | 79.7 |
| Qwen4, TP 1 | 128K, default KV | 66.67 | 1.99 | 0.83 | 2.87 | 72.4 | 72.4 |

**Recompute for your deployment** · Divide the per-GPU KV pool in `Memory after warmup` by `Maximum concurrency` for the same run and context length. This estimates the KV share for one full-length request. [vLLM accounts for whole blocks across cache groups](https://docs.vllm.ai/en/latest/api/vllm/v1/core/kv_cache_utils/). Check fresh startup logs on your hardware.

- **DeepSeek** used Engram host offload and DSpark at 1M. We used the larger graph cost across ranks. KV is about `26.68 ÷ 14.04 ≈ 1.90 GiB` per GPU. Holding other costs constant and assuming 64 tokens per block plus 1,065 fixed blocks gives `26.68 × (2,048 + 1,065) ÷ 244,979 ≈ 0.34 GiB` at 128K. Disabling DSpark in the simple preset may change graph and activation costs.
- **Qwen4** used about `54.65 ÷ 7.77 ≈ 7.03 GiB` of KV per request in the 1M daily run and `56.52 ÷ 19.71 ≈ 2.87 GiB` in the 128K simple run. Precision, decoding and cache layout differ. Extending the simple profile to 1M alone gives an estimated `56.52 × (964 + 13) ÷ 2,641 ≈ 20.91 GiB` of KV and 90.4 GiB total, assuming 1,088 tokens per block and 13 fixed blocks.
- **Leave headroom**. Both 1M estimates use startup data from an existing deployment. Qwen4 at 128K uses a quick deployment run. Recheck the current build under your concurrency level. Monitoring may show about 126 GiB at 128K for Qwen4 after full pool allocation. Account for [vLLM memory budgets](https://docs.vllm.ai/en/latest/configuration/engine_args/), varying image sizes, startup and fragmentation. These figures do not guarantee startup on a GPU of the same capacity.

## 3. Start foreground inference

Choose one line and wait for `runtime_digest`. The launcher passes `CUDA_VISIBLE_DEVICES` through unchanged. Follow the device allocation from your scheduler if one is present.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image
```

`--tp` sets GPUs per replica. `--dp` sets the replica count, initially 1. Capacity depends on memory, context, concurrency and weights. Qwen defaults to TP 1. DeepSeek defaults to TP 4 with Engram CPU offload in the quick profile. See the [DeepSeek configuration](../deployment/examples/engine-deepseek.toml) for custom tuning.

`serve` and `harness` default to `daily`. Add `--preset simple` to both for 128K. Use the same preset on every foreground and background vision process and the Harness. ASR and clients need no preset flag. Start with the preset, apply the TOML from `--config`, then apply explicit CLI flags. A port-only file keeps the preset's inference optimizations. A complete `model.profile` JSON file supplies all engine options and cannot be mixed with presets or inline tuning.

| Setting | 1M daily (default) | 128K simple |
|---|---|---|
| Vision and Harness context | 1,048,576 | 131,072 |
| Qwen4 | NVFP4 KV, FP8 indexer, MTP 3, prefix unit 64 | Model default KV, no speculative decoding |
| Qwen4 scheduling | Up to 8,192 tokens per batch and 40 sequences, memory fraction 0.91, tuned prefill and decode graph sizes, FlashInfer autotuning off | vLLM selects batch and graph sizes, memory fraction 0.90 |
| DeepSeek | DSpark 5, up to 128 sequences, vLLM manages the memory pool | No speculative decoding, memory fraction 0.90 |
| Harness | English by default, `--language zh` for Chinese, Codex auto-compaction at 850,000 | English with optional Chinese, auto-compaction at 106,496 |

Both presets default to a 512-token thinking budget and offload DeepSeek Engram to host RAM. Continuous inference defaults to 15 seconds of idle retention with next-frame preprocessing and incremental updates. `--continuous-idle-s 0` disables all three. Use `--speculative off` to disable only speculative decoding or `--kv-cache-dtype auto` for automatic Qwen4 KV selection. Changing only `--max-model-len` and `--context-window` preserves other preset options.

<a id="gpu-tuning"></a>

### GPU settings

Run `python sky.py doctor engine` with the same model, GPU selection and options as `serve`. The command checks that TP × local DP fits the visible GPU count and reports device memory, shared memory and the graph plan. At startup, `runtime.prefill_sizes` and `runtime.decode_sizes` show the grids resolved by vLLM.

| Daily preset option | Effect |
|---|---|
| `--graph-policy auto` (default) | Qwen4 combines platform sizes with common screen inputs. DeepSeek extends shared grids of up to 512 tokens and preserves dedicated platform grids. |
| `--graph-policy desktop` | Use the desktop prefill grid up to 3,328 tokens for Qwen4 or 2,048 for DeepSeek. vLLM sizes decode graphs for DeepSeek and for Qwen4 above 40 concurrent sequences. |
| `--graph-policy vllm` | Leave graph sizing to vLLM. Use this for a direct comparison. |
| `--max-num-batched-tokens` / `--max-num-seqs` | Set the batch token budget and concurrent sequence limit. The budget must cover at least one token per sequence. |

In TOML, set `graph_policy` under `[engine]` and the two limits under `[engine.tuning]`. A custom `compilation_config` replaces automatic sizing. `--enforce-eager` disables graph capture.

On four H200 GPUs with DeepSeek TP4 and DSpark 5, extending the prefill grid from 512 to 2,048 tokens reduced mean time to first token from 124.53 to 88.51 ms across 64 follow-up requests. Each request added 599 or 678 tokens from a 1280 × 736 image and text. Graph memory rose from 4.72 to 5.37 GiB per GPU.

For DeepSeek, `engram_table_bytes_per_copy` estimates the combined weight and scale bytes for one copy of all Engram tables. Count separate engine instances independently. With `--daily-image`, `SKYDIVELIGHT_SHM_SIZE` sets Docker shared memory (default `16g`).

The Docker image supplies vLLM. The current checkout supplies the inference engine and its presets. For same-host inference, choose loopback TCP or a [Unix socket](#unix-socket). Section 5 covers a dedicated English ASR service.

<a id="memory"></a>

## 4. Start the dedicated compaction instance

The recommended deployment runs the foreground on `9000` and a separate background instance on `9001`. Run the line for the model chosen in step 3. Use identical weights, context, sampling settings and code on disjoint GPU groups. Wait for both engines to be ready before starting the Harness.

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=2 python3.12 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image
```

| Deployment | Options for both `doctor harness` and `harness` |
|---|---|
| Separate instances (recommended deployment) | `--background 127.0.0.1:9001` |
| Single instance (default when no background is configured) | `--background shared` with no instance on port `9001` |
| Two DP ranks in one deployment | Start the engine with `--dp 2` and use `--background shared --background-rank 1` |
| Disable async compaction | Skip the second instance and explicitly set `--background off` |

**Shared mode performance.** Compaction still runs asynchronously. Summarization, prefill and catch-up compete with the live session for compute and KV cache. Responses can take longer and throughput may drop during compaction. Separate instances exchange roles at handoff. Use `--prefill-import` only when the deployment supports it.

With background compaction enabled, the 1M daily trigger is 393,216 tokens and the 128K simple trigger is 49,152. Adjust `--compact-threshold`, `--compact-reserve`, `--compact-timeout` and `--summary-words` within the context budget. Use `--background off` to disable a configured background.

## 5. Start speech recognition

Choose one command. For DeepSeek with two instances, run the first command on the ASR host. Set `ASR_IP` to the address the Harness uses to reach it on TCP 9100. Use the second command for Qwen4 or the third for a shared DeepSeek instance on the same machine.

```bash
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py asr ./models/asr --host ASR_IP --port 9100
CUDA_VISIBLE_DEVICES=1 python3.12 sky.py asr ./models/asr --port 9100
CUDA_VISIBLE_DEVICES=4 python3.12 sky.py asr ./models/asr --port 9100
```

The ASR service starts vLLM and reports `ready speech` when it can accept audio. If a running model already exposes a local HTTP Unix socket, connect to it with the commands below. Stopping the ASR service leaves that model running.

```bash
python3.12 sky.py install asr --backend gateway
python3.12 sky.py asr --upstream /path/to/asr.sock --served-model-name speech
```

For optional English recognition on CPU, run `python sky.py install asr --current --backend nemotron` in a separate environment and start `skydivelight asr /models/english --backend nemotron --port 9101`. This requires compatible Nemotron weights and Transformers support. Set both `--asr 127.0.0.1:9100 --asr-en 127.0.0.1:9101` on the Harness to offer a separate English route. With only the primary endpoint, it handles both languages. Omit both for video only.

<a id="network"></a>

## 6. Check connections and start the Harness

```bash
python3.12 sky.py doctor harness --model deepseek --online --engine 127.0.0.1:9000 --background 127.0.0.1:9001 --asr ASR_IP:9100 --daily-image
python3.12 sky.py harness --model deepseek --host SERVER_IP --port 7443 --engine 127.0.0.1:9000 --background 127.0.0.1:9001 --asr ASR_IP:9100 --allow-input --daily-image
```

`runtime` is an alias for `harness`. For Qwen4, use `--model qwen` on both lines. For local speech use `--asr 127.0.0.1:9100`. For a shared instance replace `--background 127.0.0.1:9001` with `--background shared` on both lines. Both models target **2 Hz** by default. Set a positive target with `--hz` on the Harness. There is no fixed server cap or client override. Actual throughput depends on the model, screen stream and hardware. `--thinking-budget` sets the session budget and `--max-thinking` limits user choices. `--allow-input` offers keyboard and pointer control subject to local approval.

<a id="unix-socket"></a>

### Optional Unix sockets on the same host

When the Harness and inference engine share a Linux host and OS account, use a Unix socket instead of a TCP inference port. This example uses two separate DeepSeek instances. Create a dedicated directory and use a separate terminal for each process. Wait for inference readiness before starting the Harness.

```bash
install -d -m 700 "$HOME/.skydivelight/run"
CUDA_VISIBLE_DEVICES=0,1,2,3 python3.12 sky.py serve ./models/deepseek --model deepseek --daily-image --socket "$HOME/.skydivelight/run/front.sock"
CUDA_VISIBLE_DEVICES=4,5,6,7 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image --socket "$HOME/.skydivelight/run/back.sock"
python3.12 sky.py harness --model deepseek --daily-image --host SERVER_IP --engine "unix://$HOME/.skydivelight/run/front.sock" --background "unix://$HOME/.skydivelight/run/back.sock" --asr ASR_IP:9100 --allow-input
```

- Give the engine `--socket /absolute/path` without `--host` or `--port`. Use `--engine unix:///absolute/path` on the Harness. Both paths must refer to the same socket. The launcher mounts its directory at the same path in the container. Both processes use a private lease alongside the socket. Use a dedicated directory, never your home directory or a shared temporary folder.
- For separate Qwen4 processes, replace their port options with `--socket` paths ending in `front.sock` and `back.sock`. Pass `--engine "unix://$HOME/.skydivelight/run/front.sock" --background "unix://$HOME/.skydivelight/run/back.sock"` to the Harness. Keep versions identical.
- Only the Harness to vision connection changes. Desktop clients still connect to `SERVER_IP:7443`. WebRTC and speech use their existing routes. Omit `--asr ASR_IP:9100` if speech is off. Omit `--allow-input` for view-only access. Desktop sessions follow ongoing goals by default. Set `--no-continuous-task` or `continuous_task = false` under `[server]` to end each task on a terminal status. This setting is independent of the inference cache retention window.

**Separate hosts**. Loopback TCP under the same OS account and install home shares a private random lease automatically. For separate hosts or users, create a random value once and transfer it securely. Restrict both copies to the owner. Use separate leases for foreground and background. This example runs the Qwen4 foreground on `ENGINE_IP` and uses the background from step 4 on the Harness host at port `9001`.

```bash
(umask 077 && set -C && openssl rand -hex 32 > "$HOME/engine.lease")
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py serve ./models/qwen --host ENGINE_IP --lease-file "$HOME/engine.lease" --trust-local-tokenizer --daily-image
python3.12 sky.py harness --host SERVER_IP --engine ENGINE_IP:9000 --lease-file "$HOME/engine.lease" --background 127.0.0.1:9001 --daily-image
```

The lease identifies the inference deployment. Use `--background-lease-file` for a separate background lease. Desktop signaling, inference and ASR each have independent transport settings. Plain TCP is unencrypted. For desktop TLS, use `--access trusted` on both ends to pin the server or configure mutual TLS with the [Harness](../deployment/examples/desktop-server.toml) and [client](../deployment/examples/desktop-client.toml) examples.

<a id="client"></a>

Desktop signaling defaults to `external` for new profiles. Existing certificate settings and pinned identities retain TLS. Access mode applies to every named route in one profile. Use separate profiles for different access modes. With `trusted`, set `[network].server_name` on both ends to the certificate name if the bind address differs from the client-facing host.

## 7. Install and connect clients

Use a matching checkout on the client machine. Run commands from its root with Python 3.11+ and `venv`. Replace `SERVER_IP` with the reachable Harness host. The installer uses `~/.skydivelight` by default. On Windows and Linux, `--local-media` checks the RTC library and codecs offline. Run `--online` separately to check the server catalog and compatibility. Neither check shares a screen or opens the microphone.

### Windows

Use x64 Python 3.11+ with Tk and the [Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). The default installer checks the capture source fingerprint, verifies the DLL by SHA-256 and separately verifies the upstream RTC archive. Preflight never requests desktop, microphone or input permissions.

- For a private repository, install [GitHub CLI](https://cli.github.com/) and run `gh auth login` with a member account. A private download may otherwise return 404. Public releases need no login.
- Alternatively, download `skydivelight_capture.dll` from the [matching native release](https://github.com/taintaintainu/skydivelight/releases/tag/native-windows-x64-4a8ab5552ad9) into `dist/native-windows-x64-4a8ab5552ad9/` under the repository root. The installer verifies this local copy. For two trusted matching DLLs, pass `--native-dir PATH` pointing to the capture library and `datachannel.dll`. Python packages still require an index or local cache.
- To build modified sources, add `--build-native` to preflight and installation. Install Visual Studio's Desktop development with C++ workload and the Windows SDK with C++/WinRT. End sharing and quit the app before updating a library in use.

```powershell
py sky.py doctor client --preflight
py sky.py install client
py sky.py doctor client --local-media
py sky.py doctor client --server SERVER_IP:7443 --online
py sky.py client --server SERVER_IP:7443
```

- Review the summary before **Start**. The default shares all displays and grants the available microphone and keyboard/mouse permissions. For a first session without input, omit `--allow-input` on the Harness. To exclude audio, leave speech unconfigured on the Harness.
- For a narrower target, edit the installed [client template](../deployment/examples/url-client.toml) and launch with `py sky.py client --config "$HOME\.skydivelight\client.toml"` after setting its server URL. Under `[client]` set `target = "window"` with a current `hwnd` or `target = "monitor"` with a current `monitor` handle. Set `manual_priority = true` to yield to local input.
- **F8** pauses keyboard and mouse control while sharing continues. **F9** resumes control. **Ctrl+Alt+F8** toggles an authorized microphone. **F10** stops sharing.

### macOS

Use Apple Silicon, macOS 15+, arm64 Python, Git and Xcode tools with Swift and a macOS 15 SDK or newer. Replace `/path/to/openssl` with an arm64 OpenSSL prefix containing `include/openssl`, `lib/libssl.a` and `lib/libcrypto.a`. The app self-check loads the bundled native libraries, TLS and codecs without accessing devices.

```bash
python3 sky.py install client --openssl /path/to/openssl
dist/skydivelight.app/Contents/MacOS/skydivelight --self-check
open dist/skydivelight.app
```

1. Enter `SERVER_IP:7443` and click **Check**, or use **Open Config…** with an edited [macOS profile](../deployment/examples/macos-client.toml).
2. Open **Permissions…** to allow screen recording. Reopen the app if prompted. Click **Refresh**, then choose the target under **Share**.
3. For voice, allow microphone access, select **Microphone** and check the device. Enable **Keyboard and mouse control** only if needed and grant Accessibility. Manual priority also needs Input Monitoring. Recheck these choices after changing targets.
4. Select **Start Session**. Once the microphone is ready, say “Describe the current window” to verify voice input. Select **Stop** to end sharing.

### Linux/X11

Use a dedicated local X11 server, libxcb and the [Linux RTC library](#linux-native). Install `libxcb1` on Ubuntu 24.04. The installer provides Python X11 bindings. For Qwen4, replace both occurrences of `--model deepseek` below with `--model qwen`.

```bash
python3.12 sky.py install client
python3.12 sky.py doctor client --headless --local-media
python3.12 sky.py doctor client --headless --server SERVER_IP:7443 --model deepseek --online
```

On Linux, `native_launcher: external_required` means you must supply an X11 allocation. For an isolated video-only check, run this whole block in an interactive Bash terminal with `xvfb-run` and `xauth` (Ubuntu packages `xvfb` and `xauth`). It creates a blank temporary display. Press **Enter** to close the stop pipe and revoke sharing. Never substitute your personal display.

```bash
xvfb-run -a -s "-screen 0 1920x1080x24 -nolisten tcp" bash -s <<'X11'
private_display="$DISPLAY"
read -r -p "Press Enter to stop sharing. " </dev/tty | python3.12 sky.py client --headless --server SERVER_IP:7443 --model deepseek --display "$private_display" --width 1920 --height 1080 --control-fd 0 --share-video
X11
```

For a managed session, the owner supplies a single BGRX TrueColor screen, its exact dimensions and the inherited read end of a pipe (fd 0 above). A byte or EOF stops the session. Use `--no-shm` to try GetImage if shared memory fails. Input requires XTEST and `--allow-input` on both sides. Audio requires a separate virtual PCM feed via `--virtual-audio-fd`. The client never opens the host microphone.

## 8. Configuration, upgrades and troubleshooting

### A minimal configuration

Save the following as `harness.toml` to change only the desktop port.

```toml
[network]
port = 7444
```

```bash
python3.12 sky.py harness --config harness.toml --model deepseek --daily-image --print-config
python3.12 sky.py harness --config harness.toml --model deepseek --daily-image --port 7555 --print-config
```

The second command changes only the port to 7555. Both commands exit without starting a service. Add `--background 127.0.0.1:9001` for a separate instance. Without an explicit background, each model runs compaction in a separate session on its own foreground instance. Disable it with `--background off` or put `background = false` before the first TOML table and omit `[background]` and `[memory]`.

- The Harness inherits the engine's thinking budget unless you set `[sampling].thinking` or `--thinking-budget`. The client can adjust it within the advertised range. Keep `--max-thinking` at least as high as the session budget.
- `[cli].auto_compact_token_limit` governs Codex CLI context accounting. `[memory].threshold` triggers asynchronous model history compaction. The CLI limit must fit the context window. The memory trigger must leave room for the configured reserve.
- `client --language zh` overrides the language for one launch. Windows restores the saved UI preference when the flag is absent. Target selection, input and editable settings still follow the session configuration.
- Run `python3.12 sky.py download ./models/deepseek` on a local model directory to check its configuration, index and shard set. This checks file completeness, not tensor contents or runtime compatibility.

- Each role has `--help`. Use `--print-config` for an offline preview with leases and keys redacted. `install --dry-run` only prints the installation plan. On a launch command, `--dry-run` runs local checks. `doctor harness --online` checks inference and speech. `doctor client --online` probes the desktop endpoint.
- CLI flags override `--config PATH`. TOML paths are relative to the file. CLI paths are relative to the current directory. Without a file you can set `SKYDIVELIGHT_ENGINE`, `SKYDIVELIGHT_BACKGROUND`, `SKYDIVELIGHT_ASR`, `SKYDIVELIGHT_ASR_EN` and `SKYDIVELIGHT_SERVER`. For multiple models use the [multi-model example](../deployment/examples/multi-server.toml).
- Use the same release for the client, native libraries, Harness and inference package. The desktop connection requires catalog v3. The only action protocol is `short_js`.
- End sharing before stopping the Harness, ASR, background and foreground inference with Ctrl+C in each terminal. Restore code, native libraries and environment together on rollback.

| Symptom | First check |
|---|---|
| Install fails | For engine images check Docker and Buildx. For the Harness check PyPI, npm registry, GitHub access and runtime libraries. Only local RTC builds need CMake, C++ and OpenSSL headers. |
| CUDA compilation fails | Driver mounts, `CUDA_HOME`, `nvcc` and assigned devices. Keep host-specific driver repairs outside the application |
| Resident identity mismatch | Compare code version, actual engine version, model, lease, rank and context |
| Signaling works but no media | Check ICE routing and UDP ports, then run the local media test |
| No microphone choice | Check ASR readiness, Harness endpoints and local permissions |
| No control option | Check `--allow-input`, streaming typing capability and local approval |
