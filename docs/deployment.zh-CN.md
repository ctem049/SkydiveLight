# 部署 skydivelight

[English](deployment.md) · [简体中文](deployment.zh-CN.md) · [快速开始](../README.zh-CN.md#quick-start)

已有服务时只需要[安装客户端](#client)。推荐部署包含两个独立的推理实例，分别负责实时交互和异步压缩。可以在同一台机器上用不同的 GPU 启动。先以只读方式确认连接与语音，再按需授权输入。

## 连接关系

```text
Windows / macOS / X11
  ├── TCP 7443 控制与连接协商 ──► Harness ──► 前台推理 9000
  └── WebRTC 音视频 ────────────►    │    ├──► 独立后台推理 9001
                                     │    └──► ASR 服务 9100
                                     └── 本地 Codex CLI
```

将 `SERVER_IP` 换成客户端可访问的 **Harness 地址**。两个进程位于同一台主机时，可用 `127.0.0.1`。Harness 将观察输入发送给推理引擎，同时将音频流发送给 ASR 服务。

Harness 默认监听回环地址，使用 `--host SERVER_IP` 指定其他监听地址。信令使用 TCP 7443。WebRTC 单独传输音视频，默认使用 UDP 50000–50100。

<a id="install"></a>

## 1. 准备环境

从仓库根目录操作，各主机使用同一版代码。Linux x86-64 准备 Python 3.11+ 和 venv，建议 3.12。已有 Conda 环境时可直接使用它的 Python 运行安装器，默认仍会隔离各角色。Ubuntu 24.04 可先装 `sudo apt-get update && sudo apt-get install -y python3.12-venv ca-certificates`。推理主机还需要能访问 GPU 的 Docker、Buildx 与 NVIDIA Container Toolkit。

**先检查，再安装。** 在推理主机选对应模型运行第一条。Qwen4 将 `deepseek` 改为 `qwen`，单实例加 `--shared`，已有权重加 `--weights 目录`。第二条在语音主机运行。

```bash
python3.12 sky.py doctor server --preflight --model deepseek
python3.12 sky.py doctor asr --preflight
```

预检显示磁盘、可见 GPU 和空闲显存。出现 `FAIL` 后请按提示修复，再执行一次。`WARN` 表示存在待确认条件。推理镜像尚未安装时，容器内 GPU 探测会跳过，安装后再查一次。选择原生 vLLM 时给服务端预检加 `--native-engine`，不会访问 Docker。驱动库不匹配需由宿主机管理员处理。

<a id="linux-native"></a>

### 单独安装 Harness

只有前后台视觉推理使用 Docker。Harness、ASR 和客户端使用各自的 Python 环境。已有远端推理服务时，下面两条命令足够安装 Harness，无需本地 GPU、Docker、npm 或编译器。安装过 `server` 的主机可跳过这一步。

```bash
python3.12 sky.py doctor harness --preflight
python3.12 sky.py install harness
```

- **Codex CLI** 由 Python 直接下载官方 npm Registry 提供的 Linux 0.150.1 平台包。安装器先验证 SHA-512，再提取可执行文件，检查版本并运行隔离协议测试。无需安装 Node.js。已安装的可执行文件继续接受版本和协议检查。
- **RTC** 在 Linux x86-64 上默认使用预编译的 libdatachannel v0.25.0。请准备 glibc 2.34+、OpenSSL 3 及 libgcc_s。安装器核对 ZIP 的 SHA-256 和库符号。Linux X11 客户端也使用此库，客户端不会下载 Codex。
- **私有仓库** 需要有仓库读取权限。可使用 [GitHub CLI](https://cli.github.com/) 执行 `gh auth login`，也可从[组件发布页](https://github.com/taintaintainu/skydivelight/releases/tag/native-linux-x64-rtc-0.25.0-767b0e8de69e)下载 `libdatachannel-0.25.0-linux-x86_64.zip` 放入仓库的 `dist/native-linux-x64-rtc-0.25.0-767b0e8de69e/`。带组件的源码安装包已包含此文件。Codex 和 Python 依赖仍需网络。
- **本地编译 RTC** 时给预检和安装命令加 `--host-build`。这只影响缺失的 RTC 库。已有组件会复用，想独立重建可指定新的 `SKYDIVELIGHT_HOME`。Linux 非 x86-64 主机默认走源码编译，仍需确认目标平台和其他依赖。Ubuntu 上可用以下命令准备工具。

```bash
sudo apt-get update && sudo apt-get install -y cmake build-essential libssl-dev pkg-config ca-certificates
```

### 选一种安装方式

**推荐用日用镜像**。需要 Linux x86-64、Docker、NVIDIA Container Toolkit，以及有权使用 GPU 的 Docker 环境。在宿主机运行下列命令。安装器从[官方 Qwen4 镜像](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4)构建视觉推理镜像，不替换其中的 vLLM。Qwen4 和 DeepSeek 共用该构建。Harness、模型下载和可选语音识别在宿主机的独立环境中运行。

下方安装命令适用于同机部署。语音另机运行时，推理机去掉 `--with-asr`，在语音机安装同版代码并运行 `python3.12 sky.py install asr`。语音权重也在语音机上下载。

首次启动可能下载编译资源并构建内核。容器退出时不会保留临时目录中的缓存。离线部署前请在实际镜像中验证所需资源。DeepSeek 的 Engram 还需要主机内存，两个独立实例分别分配。

```bash
python3.12 sky.py install server --with-asr --dry-run --daily-image
python3.12 sky.py install server --with-asr --daily-image
```

`--daily-image` 对应 `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`，预期版本为 `0.1.dev26393+gf247de72b`。安装、前后台视觉推理和 Harness 都带该选项。只安装镜像和下载工具用 `python3.12 sky.py install engine --daily-image`。单独的 Harness 主机只需安装 Harness。连接时仍传 `--daily-image`，它只指定握手时预期的 vLLM 版本，不会调用 Docker。启动器按当前用户运行容器，使用宿主网络，只读挂载模型目录。更新代码后重建镜像，确保两端使用同一版源码。

**选择原生 Python 安装**时，去掉安装、前后台推理与 Harness 命令中的全部 `--daily-image`，使用独立的 `0.36.0rc1.dev694+g63e71198a` wheel。该构建与日用镜像不同。版本不一致会导致握手失败，不能仅改写版本字符串。两种方式都可去掉 `--with-asr` 省略语音服务。默认宿主目录为 `~/.skydivelight`，可在所有终端设置同一 `SKYDIVELIGHT_HOME`。

**已有 Conda、venv 或 uv 环境**可在激活后用 `--current`，它在当前解释器中安装所需依赖并运行 `pip check`。请使用有 pip 的独立环境。uv 建环境可用 `uv venv --seed --python 3.12`。下面以三个已有 Conda 环境为例，每行单独运行。

```bash
conda run -n vision python sky.py install engine --current
conda run -n speech python sky.py install asr --current
conda run -n desktop python sky.py install harness --current
```

如果视觉推理也装在 Conda 环境，推理端和 Harness 都去掉 `--daily-image`。如果只有 Harness 使用 Conda，连接日用推理镜像时仍需保留 `--daily-image`。启动时将下文的 `python3.12 sky.py` 换成当前环境的 `skydivelight` 或 `python -m skydivelight`。例如 `conda run --no-capture-output -n desktop skydivelight harness --host SERVER_IP`。`python sky.py` 始终选择托管环境。可将对应环境的安装命令加 `--dry-run` 查看目标解释器。

原生安装的视觉推理使用仓库锁定的 vLLM 轮子及调度器，语音识别默认用 `vllm[audio]==0.35.0`。不要混装。安装器检测到当前环境已有不同版本的 vLLM 时会停止。若已验证现有构建可用，使用 `python sky.py install engine --current --use-installed-vllm`，安装时仍检查调度接口。两端都要传相同的 `--engine-version`，值来自该推理环境的 `python -c "import vllm; print(vllm.__version__)"`。

### 自定义推理引擎镜像

根目录 Dockerfile 只提供推理引擎。将 `ENGINE_IMAGE` 指向已验证的 vLLM 基础镜像。下面的例子使用宿主网络和运行 Harness 的同一用户。容器内无需再传 `--daily-image`。

```bash
docker build --target engine --build-arg ENGINE_IMAGE="$ENGINE_IMAGE" -t sky-engine .
docker run --rm --gpus '"device=0"' --network host --user "$(id -u):$(id -g)" -e HOME=/state -v "$HOME/.skydivelight:/state/.skydivelight" -v "$PWD/models:/models:ro" --entrypoint skydivelight sky-engine serve /models/qwen --trust-local-tokenizer
```

确保容器用户可写运行目录和缓存，按工作负载准备共享内存。

## 2. 准备模型

推荐配置为 [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) 的两个 TP 4 实例，每个实例使用 4 张 H200。[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的两个 TP 1 实例共需 2 张 H200。[单实例部署](#memory)可将推理卡数量减半。语音识别另需一张 GPU，也可复用已有 ASR 服务。

**量化模型**可降低显存需求。部署前需验证运行时兼容性，并使用代表性任务评估推理速度、画面理解能力和动作准确率。

已有本地模型时直接传目录。需要下载时使用下面的别名。每个别名固定一个仓库版本，`--dry-run` 可查看仓库名和提交号。默认沿用 Hugging Face 的访问配置，首次下载需有访问权限和足够磁盘空间。

```bash
python3.12 sky.py download deepseek --output-dir ./models/deepseek
python3.12 sky.py download qwen --output-dir ./models/qwen
python3.12 sky.py download asr --output-dir ./models/asr
```

视觉模型二选一。默认语音模型是 Qwen3-ASR-0.6B。省略 `--output-dir` 使用 Hub 缓存并打印快照路径。`--offline` 只读本地缓存。其他仓库需要显式传 `--revision`，下载成功不保证推理适配。每个版本使用独立目录。

<a id="vram"></a>

### 1M 和 128K 预设的显存预算

#### 开启异步压缩时的选卡建议

按一个活跃桌面会话估算。下表只计视觉推理与异步压缩，语音识别另用一张 GPU，DeepSeek 的 Engram 另占主机内存。请先看每张卡能否容纳对应的分片。

| 模型与后台部署 | 视觉卡数 | 1M 每卡估算 | 1M 建议总量 | 128K 每卡估算 | 128K 建议总量 |
|---|---:|---:|---:|---:|---:|
| **DeepSeek，独立后台（快速开始）** | 8 | 101.69 | **960**（8 × 120） | 100.13 | **960**（8 × 120） |
| DeepSeek，共享实例 | 4 | 103.59 | 512（4 × 128） | 100.47 | 480（4 × 120） |
| **Qwen4，独立后台（快速开始）** | 2 | 79.71 | **192**（2 × 96） | 72.36 | **176**（2 × 88） |
| Qwen4，共享实例 | 1 | 86.74 | 104 | 75.23 | 96 |

单位均为 GiB。建议值按每卡估算值除以 0.85，再向上取到 8 GiB 的整数倍，最后乘卡数。这样为预填波动、旧会话延迟释放和碎片预留至少 15% 的容量。这个比例只用于选卡，不修改 `gpu_memory_utilization`。vLLM 会预分配缓存池，实际监控占用可能高于表中估算。

- **共享实例**只计一份权重、激活峰值和图开销。前台继续推理时，后台先生成摘要，再准备压缩后的新会话并追赶增量。为稳妥起见，按前后台各一条满长度请求的 KV 预留，不扣除前缀复用。实际在 384K 或 48K 触发时，通常用不到两份满上下文。以 DeepSeek 1M 为例，`91.11 + 3.31 + 5.37 + 2 × 1.90 = 103.59`，建议每卡 128 GiB。
- **独立后台**在切换后会接管前台，两组都要能独立执行完整推理。每组计一份完整实例和一条满长度请求的 KV。以 Qwen4 1M 为例，每卡 `68.83 + 1.45 + 2.40 + 7.03 = 79.71`，建议每卡 96 GiB，合计 192 GiB。
- **关闭压缩**时，按独立后台一行的每卡估算，只保留前台那组卡。多桌面并发时需另算并发请求和压缩重叠，按实际工作负载压测。

#### 启动日志中的单实例用量

下面按一条满长度请求计算，长度含视觉 token。各项单位均为 GiB。`weights + non-torch` 已包含权重，单卡四项相加后乘 TP 卡数得到整组估算。DeepSeek 128K 为外推值。

| 模型 | 配置 | 权重及非 Torch 开销 | 激活峰值 | CUDA Graph | 单请求 KV | 每卡估算 | 整组估算 |
|---|---|---:|---:|---:|---:|---:|---:|
| DeepSeek，TP 4 | 1M，DSpark 5 | 91.11 | 3.31 | 5.37 | 1.90 | 101.7 | 406.8 |
| DeepSeek，TP 4 | 128K，外推 | 91.11 | 3.31 | 5.37 | 0.34 | 100.1 | 400.5 |
| Qwen4，TP 1 | 1M，NVFP4 KV + MTP 3 | 68.83 | 1.45 | 2.40 | 7.03 | 79.7 | 79.7 |
| Qwen4，TP 1 | 128K，默认 KV | 66.67 | 1.99 | 0.83 | 2.87 | 72.4 | 72.4 |

**如何复算** · 同一次启动日志中，取 `Memory after warmup` 里的单卡 KV 池大小，除以该长度的 `Maximum concurrency`，估算一条满长度请求的 KV 份额。[vLLM 按各缓存组的整块占用计算容量](https://docs.vllm.ai/en/latest/api/vllm/v1/core/kv_cache_utils/)。请用目标机器上的实际日志复核。

- **DeepSeek** 的 1M 记录启用 Engram 主机卸载和 DSpark，图开销取各分片较大值。KV 约 `26.68 ÷ 14.04 ≈ 1.90 GiB`。假设每块 64 tokens，另有 1,065 块固定用量，其他开销不变，128K 的 KV 约 `26.68 × (2,048 + 1,065) ÷ 244,979 ≈ 0.34 GiB`。简配关闭 DSpark，图和激活开销可能随之变化。
- **Qwen4** 的 1M 日用记录中 KV 约 `54.65 ÷ 7.77 ≈ 7.03 GiB`。128K 简配记录中 KV 约 `56.52 ÷ 19.71 ≈ 2.87 GiB`。两档的精度、解码方式和缓存布局都不同。若只把简配扩到 1M，按每块 1,088 tokens、另有 13 块固定用量外推，KV 约 `56.52 × (964 + 13) ÷ 2,641 ≈ 20.91 GiB`，单卡合计约 90.4 GiB。
- **选卡时留余量**。两项 1M 估算依据既有部署的启动日志，128K Qwen4 依据快速部署记录。新版本和并发实测仍需单独核对。整池分配后，128K Qwen4 监控读数可接近 126 GiB。请考虑 [vLLM 显存预算](https://docs.vllm.ai/en/latest/configuration/engine_args/)、视觉输入波动、初始化和显存碎片。表中数字不能保证同容量的卡可以启动。

## 3. 启动前台推理

选一行运行，等待 `runtime_digest`。`CUDA_VISIBLE_DEVICES` 直接传给子进程，不会按其他 GPU 编号再映射一次。调度平台已分配设备时，按平台约束设置或沿用它提供的值。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image
```

`--tp` 是每个副本使用的卡数，`--dp` 是副本数，默认 1。示例卡数沿用原快速配置，实际容量取决于显存、上下文、并发和模型。Qwen 默认 TP 1，DeepSeek 默认 TP 4 并沿用 Engram CPU offload 配置。自定义 DeepSeek 调优可用 [引擎示例](../deployment/examples/engine-deepseek.toml)。

直接使用 `serve` 和 `harness` 时默认采用 `daily`。两者都可加 `--preset simple` 切到 128K。给前后台所有视觉进程和 Harness 选同一档。语音和客户端不需要该参数。配置依次取自预设、`--config` 指定的 TOML、显式命令行参数。只写端口也会保留所选预设的推理优化。完整的 `model.profile` JSON 独立提供引擎参数，不能与预设或内联调优混用。

| 参数 | 1M 日用（默认） | 128K 简配 |
|---|---|---|
| 视觉推理与 Harness 上下文 | 1,048,576 | 131,072 |
| Qwen4 | NVFP4 KV、FP8 索引、MTP 3、前缀粒度 64 | 模型默认 KV，关闭推测解码 |
| Qwen4 调度 | 每批最多 8,192 tokens、40 条序列，显存比例 0.91，复用预填和解码图尺寸，关闭 FlashInfer 自动调优 | vLLM 选择批次与图尺寸，显存比例 0.90 |
| DeepSeek | DSpark 5、最多 128 条序列，显存池由 vLLM 管理 | 关闭推测解码，显存比例 0.90 |
| Harness | 默认英文，中文示例显式指定 `--language zh`，Codex 自动压缩线 850,000 | 英文，可选中文，自动压缩线 106,496 |

两档的推理引擎均默认使用 512 tokens 的思考预算，DeepSeek 使用 Engram 主机卸载。默认续接窗口 15 秒，启用下一帧预处理和增量维护。`--continuous-idle-s 0` 同时关闭这三项。只关闭推测解码可用 `--speculative off`。Qwen4 恢复自动 KV 格式可用 `--kv-cache-dtype auto`。只改 `--max-model-len` 和 `--context-window` 保留所选档的其他选项。

<a id="gpu-tuning"></a>

### GPU 配置

给 `python sky.py doctor engine` 传入与 `serve` 相同的模型、GPU 和启动参数。它会检查可见 GPU 数是否满足 TP × 本机 DP，列出显存、共享内存和 CUDA Graph 计划。启动后的 `runtime.prefill_sizes` 和 `runtime.decode_sizes` 显示 vLLM 最终选用的分桶。

| daily 参数 | 作用 |
|---|---|
| `--graph-policy auto`（默认） | Qwen4 结合平台建议和常见画面尺寸分桶。DeepSeek 在共享分桶上限为 512 tokens 或更低时扩展 prefill 范围。平台已提供独立分桶时沿用平台配置。 |
| `--graph-policy desktop` | 使用桌面 prefill 分桶。Qwen4 上限 3,328 tokens，DeepSeek 上限 2,048 tokens。DeepSeek 和并发超过 40 的 Qwen4 由 vLLM 选择 decode 分桶。 |
| `--graph-policy vllm` | 由 vLLM 选择分桶，方便做性能对照。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | 分别设置每个 batch 的 token 预算和并发序列上限。每条序列至少要分到一个 token。 |

使用 TOML 时，`graph_policy` 放在 `[engine]`，两个上限放在 `[engine.tuning]`。自定义 `compilation_config` 会替代自动分桶。`--enforce-eager` 关闭 CUDA Graph。

四张 H200 运行 DeepSeek TP4 和 DSpark 5 时，prefill 分桶上限从 512 扩展至 2,048 tokens，64 次续接的首 token 平均延迟从 124.53 ms 降至 88.51 ms。每次输入一帧 1280 × 736 画面和文字，新增 599 或 678 tokens。每卡 CUDA Graph 显存从 4.72 GiB 增至 5.37 GiB。

DeepSeek 的 `engram_table_bytes_per_copy` 估算一份完整 Engram 表的权重和缩放系数总字节数。独立部署的前后台实例分别计算。使用 `--daily-image` 时，通过 `SKYDIVELIGHT_SHM_SIZE` 指定 Docker 共享内存，默认 `16g`。

Docker 镜像提供 vLLM，推理引擎及预设使用当前仓库的代码。同机推理可使用回环 TCP 或 [Unix socket](#unix-socket)。第 5 节介绍如何单独配置英文 ASR 服务。

<a id="memory"></a>

## 4. 启动独立的异步压缩实例

推荐将前台实例部署在端口 `9000`，后台实例部署在端口 `9001`。根据第 3 节选定的模型执行对应命令。两个实例使用相同的权重、上下文长度、采样参数和代码版本，分别占用不同的 GPU。两个实例均就绪后，再启动 Harness。

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=2 python3.12 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image
```

| 场景 | 在 `doctor harness` 与 `harness` 中使用 |
|---|---|
| 前后台独立（推荐部署） | `--background 127.0.0.1:9001` |
| 单实例共享（未配置后台时的默认行为） | `--background shared`，无需启动端口 `9001` 的实例 |
| 同一部署的两个 DP rank | 引擎用 `--dp 2`，Harness 用 `--background shared --background-rank 1` |
| 关闭异步压缩 | 跳过第二个实例，显式用 `--background off` |

共享模式下，摘要生成、预填充和增量同步仍异步执行，但与前台推理共用算力和 KV 缓存，压缩期间可能增加响应延迟、降低吞吐量。双实例部署在压缩交接后交换前后台职责。仅在部署支持跨卡 KV 导入时启用 `--prefill-import`。

启用后台后，1M 日用在 393,216 tokens 触发压缩，128K 简配在 49,152 tokens 触发。可用 `--compact-threshold`、`--compact-reserve`、`--compact-timeout` 和 `--summary-words` 调整。`--background off` 可关闭配置中已有的后台。

## 5. 语音识别

以下三条命令任选一条。DeepSeek 双实例使用第一条，在 ASR 主机上运行。将 `ASR_IP` 换成 Harness 可访问的 ASR 地址，端口为 TCP 9100。Qwen4 同机部署使用第二条，DeepSeek 共享实例同机部署使用第三条。

```bash
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py asr ./models/asr --host ASR_IP --port 9100
CUDA_VISIBLE_DEVICES=1 python3.12 sky.py asr ./models/asr --port 9100
CUDA_VISIBLE_DEVICES=4 python3.12 sky.py asr ./models/asr --port 9100
```

ASR 服务启动 vLLM，输出 `ready speech` 后即可接收音频。已有模型提供本地 HTTP Unix socket 时，可用下列命令连接。停止 ASR 服务会保留该模型进程。

```bash
python3.12 sky.py install asr --backend gateway
python3.12 sky.py asr --upstream /path/to/asr.sock --served-model-name speech
```

可选英文 CPU 后端用 `python sky.py install asr --current --backend nemotron` 安装到单独环境，再运行 `skydivelight asr /models/english --backend nemotron --port 9101`。需要兼容的 Nemotron 权重和 Transformers 构建。Harness 同时指定 `--asr 127.0.0.1:9100 --asr-en 127.0.0.1:9101` 后可切换英语识别。只有一个 ASR 服务时，中英文都由它处理。不接语音时省略两项。

<a id="network"></a>

## 6. 启动 Harness，检查连接

```bash
python3.12 sky.py doctor harness --language zh --model deepseek --online --engine 127.0.0.1:9000 --background 127.0.0.1:9001 --asr ASR_IP:9100 --daily-image
python3.12 sky.py harness --language zh --model deepseek --host SERVER_IP --port 7443 --engine 127.0.0.1:9000 --background 127.0.0.1:9001 --asr ASR_IP:9100 --allow-input --daily-image
```

`runtime` 是 `harness` 的等价命令。使用 Qwen4 时，两行都改为 `--model qwen`。同机语音用 `--asr 127.0.0.1:9100`。共享推理时，两行的 `--background 127.0.0.1:9001` 均改为 `--background shared`。两种模型的默认目标观察频率均为 **2 Hz**。服务端可通过 `--hz` 指定正数，不设固定上限。客户端无法覆盖该值，实际频率取决于模型、屏幕视频流和硬件。`--thinking-budget` 设置会话预算，`--max-thinking` 限制可选范围。`--allow-input` 允许客户端申请键鼠权限，客户端仍需单独授权。

<a id="unix-socket"></a>

### 同机可选 Unix socket

当 Harness 和推理引擎运行在同一台 Linux 机器、使用同一系统用户时，可以用 Unix socket 代替推理 TCP 端口。下面使用两个独立的 DeepSeek 实例。每个服务使用独立终端，在同一台机器上运行。先创建专用目录，等待推理就绪后再启动 Harness。

```bash
install -d -m 700 "$HOME/.skydivelight/run"
CUDA_VISIBLE_DEVICES=0,1,2,3 python3.12 sky.py serve ./models/deepseek --model deepseek --daily-image --socket "$HOME/.skydivelight/run/front.sock"
CUDA_VISIBLE_DEVICES=4,5,6,7 python3.12 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image --socket "$HOME/.skydivelight/run/back.sock"
python3.12 sky.py harness --language zh --model deepseek --daily-image --host SERVER_IP --engine "unix://$HOME/.skydivelight/run/front.sock" --background "unix://$HOME/.skydivelight/run/back.sock" --asr ASR_IP:9100 --allow-input
```

- 推理端使用 `--socket /绝对路径`，不要同时传 `--host` 或 `--port`。Harness 使用 `--engine unix:///绝对路径`，两端指向同一个文件。启动器会把专用目录按原路径挂进容器，并自动使用同目录的私有租约。不要把主目录或共享临时目录作为挂载目录。
- Qwen4 前后台独立时，将两个 `serve` 命令分别改为 `--socket` 指向 `front.sock` 和 `back.sock`，去掉原端口。Harness 传 `--engine "unix://$HOME/.skydivelight/run/front.sock" --background "unix://$HOME/.skydivelight/run/back.sock"`。两边仍用同一版本。
- 这只改变 Harness 到视觉推理的连接。客户端仍填写 `SERVER_IP:7443`，ASR 服务和 WebRTC 照常配置。未启动语音时删掉 `--asr ASR_IP:9100`。只观察时删掉 `--allow-input`。桌面会话默认持续跟进用户目标。若要在任务给出结束状态时停止跟进，可给 Harness 加 `--no-continuous-task`，或在 `[server]` 中设置 `continuous_task = false`。此设置不影响跨轮推理缓存的保留时间。

**分机连接**。同一系统用户、同一安装目录、回环 TCP 默认通过私有文件共享随机租约。分机或不同用户时，生成一次随机值，安全地提供给双方，并对两边文件设置仅本人可读写。前台和后台建议分别生成。示例把 Qwen4 前台放在 `ENGINE_IP`，后台仍使用第 4 节在 Harness 所在机器启动的 `9001` 实例。

```bash
(umask 077 && set -C && openssl rand -hex 32 > "$HOME/engine.lease")
CUDA_VISIBLE_DEVICES=0 python3.12 sky.py serve ./models/qwen --host ENGINE_IP --lease-file "$HOME/engine.lease" --trust-local-tokenizer --daily-image
python3.12 sky.py harness --host SERVER_IP --engine ENGINE_IP:9000 --lease-file "$HOME/engine.lease" --background 127.0.0.1:9001 --daily-image
```

lease 用于识别推理部署。后台实例可通过 `--background-lease-file` 指定独立的 lease。客户端信令、推理和 ASR 分别配置传输方式。明文 TCP 不加密。需要 TLS 时，可在客户端和 Harness 两端使用 `--access trusted` 固定服务端证书，或参考 [Harness 示例](../deployment/examples/desktop-server.toml)和[客户端示例](../deployment/examples/desktop-client.toml)配置双向 TLS。

<a id="client"></a>

新配置的桌面信令默认使用 `external`。已配置证书或已固定服务端身份的配置继续使用 TLS。同一配置的所有命名地址共用一种接入模式，接入模式不同的地址请分开配置。使用 `trusted` 时，若监听地址与客户端连接的主机名不同，请在两端将 `[network].server_name` 设为证书中的名称。

## 7. 安装和连接客户端

在客户端电脑上使用同版仓库，从仓库根目录执行命令。准备 Python 3.11 或更新版本及 `venv`，将 `SERVER_IP` 换成客户端能访问的 Harness 地址。安装目录默认为 `~/.skydivelight`。在 Windows 和 Linux 上，`--local-media` 离线检查 RTC 库和编解码器，`--online` 单独检查服务端目录和兼容性。两项检查都不会共享屏幕或打开麦克风。

### Windows

准备带 Tk 的 x64 Python 3.11+ 和 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。默认免编译，安装器检查采集源码版本和 DLL 的 SHA-256，另行下载并验证上游 RTC 包。预检不会申请麦克风、键鼠或桌面权限。

- 私有仓库成员可安装 [GitHub CLI](https://cli.github.com/) 并运行 `gh auth login`。如果下载返回 404，请用有仓库权限的账号登录。公开发行时无需登录。
- 也可从[对应的原生组件发布页](https://github.com/taintaintainu/skydivelight/releases/tag/native-windows-x64-4a8ab5552ad9)下载 `skydivelight_capture.dll`，放到仓库根目录下的 `dist/native-windows-x64-4a8ab5552ad9/`。安装器会验证本地副本。若已备好可信的同版采集 DLL 和 `datachannel.dll`，可给安装命令加 `--native-dir PATH`，直接使用这两个文件。Python 包仍需可访问的包源或本地缓存。
- 修改过原生代码或需要自行编译时，给预检和安装命令加 `--build-native`。此路径需要 Visual Studio 的「使用 C++ 的桌面开发」工作负载以及含 C++/WinRT 的 Windows SDK。若 DLL 正在使用，请先结束共享并退出应用再更新。

```powershell
py sky.py doctor client --preflight
py sky.py install client
py sky.py doctor client --local-media
py sky.py doctor client --server SERVER_IP:7443 --online
py sky.py client --server SERVER_IP:7443 --language zh
```

- 点「开始」前先核对共享范围。默认共享所有显示器，麦克风和键鼠控制可用时也会一并授权。首次连接若只想观察，启动 Harness 时去掉 `--allow-input`。若不想共享声音，Harness 端也不要配置语音服务。
- 若要缩小共享范围，在安装目录的[客户端配置](../deployment/examples/url-client.toml)中填写服务端 URL，再用 `py sky.py client --config "$HOME\.skydivelight\client.toml"` 启动。可在 `[client]` 下设置 `target = "window"` 和当前窗口的 `hwnd`，或设置 `target = "monitor"` 和当前显示器的 `monitor` 句柄。需要手动操作优先时，设置 `manual_priority = true`。
- **F8** 仅暂停键鼠控制，音视频仍可传输。**F9** 恢复控制，**Ctrl+Alt+F8** 切换已授权的麦克风，**F10** 结束共享。

### macOS

需要 Apple Silicon、macOS 15 或更新版本、arm64 Python、Git，以及包含 Swift 和 macOS 15 或更新版 SDK 的 Xcode 工具。将 `/path/to/openssl` 换成 arm64 OpenSSL 安装目录，其中应有 `include/openssl`、`lib/libssl.a` 和 `lib/libcrypto.a`。应用自检会加载内置原生库、TLS 和编解码器，不访问设备。

```bash
python3 sky.py install client --openssl /path/to/openssl
dist/skydivelight.app/Contents/MacOS/skydivelight --self-check
open dist/skydivelight.app
```

1. 输入 `SERVER_IP:7443`，点「检查连接」，也可用「打开配置…」载入已修改的 [macOS 配置](../deployment/examples/macos-client.toml)。
2. 在「系统权限…」中允许录屏。若系统提示，重新打开应用。点「刷新」，在「共享范围」中选择目标。
3. 使用语音时，允许访问麦克风，勾选「麦克风」并确认设备。需要操作时才勾选「键盘与鼠标控制」并授予辅助功能权限。手动操作优先还需要输入监控权限。切换目标后重新确认这些选项。
4. 选择「开始会话」。麦克风就绪后，可使用“描述一下当前窗口”验证语音输入。选择「停止」结束共享。

### Linux/X11

需要独占的本机 X11 服务、libxcb 和[Linux RTC 运行库](#linux-native)。Ubuntu 24.04 需要 `libxcb1`。安装器会安装 Python X11 绑定。连接 Qwen4 时，把下方两处 `--model deepseek` 换成 `--model qwen`。

```bash
python3.12 sky.py install client
python3.12 sky.py doctor client --headless --local-media
python3.12 sky.py doctor client --headless --server SERVER_IP:7443 --model deepseek --online
```

Linux 自检显示 `native_launcher: external_required` 表示需要自行分配 X11 环境。只验证视频时，可在装有 `xvfb-run` 和 `xauth` 的交互式 Bash 终端中整段运行下例（Ubuntu 软件包为 `xvfb` 和 `xauth`）。示例会新建一个空白的临时显示器。按 **Enter** 关闭停止管道，撤销共享。请勿换成个人桌面。

```bash
xvfb-run -a -s "-screen 0 1920x1080x24 -nolisten tcp" bash -s <<'X11'
private_display="$DISPLAY"
read -r -p "按 Enter 停止共享。" </dev/tty | python3.12 sky.py client --headless --server SERVER_IP:7443 --model deepseek --display "$private_display" --width 1920 --height 1080 --control-fd 0 --share-video
X11
```

正式接入时，管理进程需分配单个 BGRX TrueColor 屏幕，传入准确的宽高和继承的管道读取端（上例为 fd 0）。写入一个字节或关闭写端都会停止会话。共享内存不可用时可加 `--no-shm` 尝试 GetImage。键鼠控制需要 XTEST，且两端均启用 `--allow-input`。若需声音，须通过 `--virtual-audio-fd` 单独传入虚拟 PCM 音频。客户端不会打开宿主机麦克风。

## 8. 参数、升级和排障

### 最小配置示例

在 `harness.toml` 中只设置桌面端口，其他设置沿用预设。

```toml
[network]
port = 7444
```

```bash
python3.12 sky.py harness --config harness.toml --model deepseek --daily-image --print-config
python3.12 sky.py harness --config harness.toml --model deepseek --daily-image --port 7555 --print-config
```

第二条命令只把端口改成 7555。两条都不启动服务。若要连接独立后台，追加 `--background 127.0.0.1:9001`。未指定后台时，每个模型都在自己的前台推理实例上另开压缩会话。可用 `--background off` 关闭，或在 TOML 第一个表之前写 `background = false`，同时省略 `[background]` 与 `[memory]`。

- 思考预算从推理实例继承，Harness 可通过 `[sampling].thinking` 或 `--thinking-budget` 覆盖。客户端只可在服务端开放的范围内调整。`--max-thinking` 应不低于会话预算。
- `[cli].auto_compact_token_limit` 控制 Codex CLI 的上下文记账，`[memory].threshold` 控制模型历史的异步压缩。前者由上下文窗口约束，后者由记忆窗口和预留空间约束。
- `client --language zh` 只覆盖本次启动。Windows 未传入该参数时会恢复已保存的界面偏好。桌面目标、输入及可修改项仍由实际配置和会话协商决定。
- 使用现有模型目录时，`python3.12 sky.py download ./models/deepseek` 可在本地检查配置、索引和权重分片是否齐全。它不会验证每个张量的内容或替代实际加载。

- 启动命令可加 `--help`。`--print-config` 离线查看启动配置，屏蔽租约和密钥。`install --dry-run` 只打印安装计划。服务启动命令的 `--dry-run` 执行本地自检。`doctor harness --online` 检查推理和语音，`doctor client --online` 检查桌面入口。
- 命令行覆盖 `--config PATH` 指定的角色 TOML。文件内相对路径按文件位置解析，命令行路径按当前目录解析。无配置文件时可用 `SKYDIVELIGHT_ENGINE`、`SKYDIVELIGHT_BACKGROUND`、`SKYDIVELIGHT_ASR`、`SKYDIVELIGHT_ASR_EN`、`SKYDIVELIGHT_SERVER`。多模型服务使用[多模型配置](../deployment/examples/multi-server.toml)。
- 客户端、原生库、Harness 和推理包使用同一版本。桌面连接要求双方使用第 3 版能力协商协议，动作协议仅支持 `short_js`。
- 关闭时先结束客户端共享，再依次停止 Harness、ASR、后台和前台推理。各终端使用 Ctrl+C。回退时恢复配套代码、原生库和环境。

| 现象 | 先检查 |
|---|---|
| 安装失败 | 推理镜像检查 Docker 与 Buildx。Harness 检查 PyPI、npm Registry、GitHub 访问和运行库。只有本地编译 RTC 才需要 CMake、C++、OpenSSL 开发包。 |
| CUDA 编译失败 | 核对容器驱动挂载、`CUDA_HOME`、`nvcc` 和可见卡。机器特有的驱动修复应留在部署环境 |
| 推理身份不符 | 比较代码版本、引擎实际版本、模型、租约、rank 和上下文，不要关闭校验 |
| 能连接但无媒体 | 检查 ICE 路由和 UDP 端口，再运行本地媒体检查 |
| 没有麦克风选项 | 先确认 ASR 服务就绪，再核对 Harness 启动参数和本地权限 |
| 不出现控制选项 | 检查 `--allow-input`、模型流式打字能力和本地授权 |
