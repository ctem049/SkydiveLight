"""Weights are local at startup. Only the explicit download command uses the Hub."""
import json
from pathlib import Path
import re

PINS = {
    "qwen": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
    "deepseek": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522"),
    "asr": ("Qwen/Qwen3-ASR-0.6B", "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"),
}


def check_snapshot(folder):
    """Check the files advertised by this snapshot without loading the model or its tokenizer."""
    config = folder / "config.json"
    if not config.is_file() or not isinstance(json.loads(config.read_text(encoding="utf-8")), dict):
        raise ValueError(f"missing or invalid model configuration: {config}")
    formats = {".safetensors", ".sft", ".bin", ".pt", ".pth", ".ckpt", ".gguf",
               ".npz", ".h5", ".onnx", ".msgpack"}
    weights = {path for path in folder.iterdir() if path.suffix.lower() in formats}
    for index in folder.glob("*.index.json"):
        data = json.loads(index.read_text(encoding="utf-8"))
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not mapping and not index.name.endswith((".safetensors.index.json", ".bin.index.json")):
            continue
        if not isinstance(mapping, dict) or not mapping or not all(isinstance(v, str) for v in mapping.values()):
            raise ValueError(f"missing weight_map in {index}")
        for name in set(mapping.values()):
            if not name or Path(name).anchor or ".." in Path(name).parts:
                raise ValueError(f"invalid shard path in {index}")
            weights.add(folder / name)
    if not weights:
        raise ValueError(f"no model weights found in {folder}")

    # An interrupted or offline download can have some shards but no index yet.
    groups = {}
    for path in weights:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing or empty weight file: {path}")
        shard = re.fullmatch(r"(.+)-(\d+)-of-(\d+)(\..+)", path.name)
        if shard:
            base, number, total, suffix = shard.groups()
            groups.setdefault((path.parent / base, int(total), suffix), set()).add(int(number))
    for (base, total, suffix), numbers in groups.items():
        if len(numbers) != total or min(numbers) != 1 or max(numbers) != total:
            raise ValueError(f"incomplete weights for {base}{suffix}: found {len(numbers)} of {total} shards")


def download(args):
    local = Path(args.repo).expanduser()
    if local.is_dir():
        if args.revision or args.output_dir:
            raise ValueError("a local directory does not use --revision or --output-dir")
        if not args.dry_run:
            check_snapshot(local)
        print(local.resolve())
        return
    repo, revision = PINS.get(args.repo, (args.repo, dict(PINS.values()).get(args.repo)))
    if not args.revision and not revision:
        raise ValueError("specify --revision for an unlisted repository")
    options = dict(repo_id=repo, revision=args.revision or revision, local_files_only=args.offline)
    if args.output_dir:
        options["local_dir"] = str(args.output_dir.expanduser().resolve())
    if args.dry_run:
        return options
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("install the download extra or pass an existing directory to serve") from exc
    dest = Path(snapshot_download(**options))
    check_snapshot(dest)
    print(dest.resolve())
