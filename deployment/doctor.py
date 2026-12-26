"""Inspect one role. Network preflight is opt-in. No grants or real device access."""
import argparse
import asyncio
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import sys

from .config import load


async def speech_status(policy, online):
    """Report optional voice routes separately from engine health and desktop grants."""
    async def inspect(path, remote):
        try:
            if path and not Path(path).is_socket():
                return "missing_socket"
            if not online:
                return "socket_present" if path else "configured"
            from server.speech.asr import SocketRecognizer
            from shared.events import Scope
            client = SocketRecognizer(Scope("doctor", 1), path=path,
                                      connect=remote.open if remote else None)
            async with asyncio.timeout(3):
                await client.probe()
            return "gateway_ready"
        except TimeoutError:
            return "timeout"
        except (OSError, ValueError, RuntimeError, ImportError):
            return "unavailable"

    routes = {}
    for language, suffix in (("default", ""), ("en", "_en")):
        path = policy.get(f"asr{suffix}_socket")
        remote = policy.get(f"recognizer{suffix}")
        if path or remote:
            routes[language] = (path, remote)
    statuses = await asyncio.gather(*(inspect(*route) for route in routes.values()))
    return dict(zip(routes, statuses))


def engram_table_bytes(weights):
    """One logical copy, including byte scales, before sharding or replica sharing."""
    try:
        config = json.loads((weights / "config.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    model = config.get("text_config", config)
    if not isinstance(model, dict):
        return None
    rows = model.get("engram_num_embeddings")
    layers = model.get("engram_layer_ids")
    width = model.get("engram_head_dim")
    quant = model.get("quantization_config") or config.get("quantization_config") or {}
    if (not isinstance(rows, list) or not rows or not isinstance(layers, list) or len(rows) != len(layers)
            or any(type(n) is not int or n < 1 for n in rows) or not isinstance(quant, dict)
            or type(width) is not int or width < 1 or width % 32):
        return None
    dtype = quant.get("engram_embed_quant", "fp8")
    if (dtype not in ("fp8", "mxfp4") or quant.get("engram_embed_block_size", 32) != 32
            or quant.get("engram_embed_scale_dtype", "ue8m0") != "ue8m0"):
        return None
    packed = width // 2 if dtype == "mxfp4" else width
    return sum(rows) * (packed + width // 32)


def engine_memory(platform, devices):
    """Read capacity only in doctor. Never initialize a CUDA context in the launcher."""
    result = {}
    if devices:
        try:
            result["vram_bytes"] = [platform.get_device_total_memory(i) for i in range(devices)]
        except (AttributeError, OSError, RuntimeError, NotImplementedError):
            result["vram_bytes"] = None
    if sys.platform == "linux":
        import resource
        try:
            result["shm_free_bytes"] = shutil.disk_usage("/dev/shm").free
        except OSError:
            result["shm_free_bytes"] = None
        locked = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        result["memlock_bytes"] = "unlimited" if locked == resource.RLIM_INFINITY else locked
        for field, filename in (("cgroup_limit_bytes", "memory.max"), ("cgroup_used_bytes", "memory.current")):
            try:
                value = (Path("/sys/fs/cgroup") / filename).read_text().strip()
            except OSError:
                continue
            if value.isdecimal():
                result[field] = int(value)
    return result


async def check(role, config, *, online=False, local_media=False):
    result = {"role": role, "mode": "probe" if online else "offline"}
    if local_media and (role != "client" or online):
        raise ValueError("local media checks require offline client mode")
    if role == "engine":
        from .engine import options
        from inference.vllm_backend.compatibility import check_runtime
        from inference.vllm_backend.engine import prepare_options
        from inference.api import SessionOptions
        opts = options(config)
        tuning = dict(opts["options"])
        SessionOptions(**tuning.pop("sampling", {}))
        from inference.vllm_backend.tuning import adapt_platform
        plan, _ = prepare_options(opts["model"], opts["weights"], **tuning)
        policy = tuning.get("graph_policy", "vllm")
        platform = check_runtime(opts["version"])
        result.update(adapt_platform(opts["model"], plan, platform, policy))
        result.update(engine_memory(platform, result.get("required_devices")))
        result.update(graph_policy=policy, graph_plan=plan.get("compilation_config"),
                      tp=plan["tensor_parallel_size"], dp=plan["data_parallel_size_local"],
                      kv=plan.get("kv_cache_dtype", "auto"),
                      engram_cpu_offload=plan.get("engram_config", {}).get("cpu_offload"))
        if opts["model"].name == "DEEPSEEK":
            result["engram_table_bytes_per_copy"] = engram_table_bytes(opts["weights"])
        result.update(adapter=opts["model"].name, runtime=opts["version"])
        return result
    if not local_media:
        result["desktop_access"] = config.get("access", {}).get("mode", "manual")
    if not find_spec("av"):
        raise RuntimeError("install the PyAV extra for this role")
    mac = role == "client" and sys.platform == "darwin" and config["client"].get("platform") == "macos"
    if mac and not config.get("rtc", {}).get("library"):
        from client.platform.macos.bridge import library_path
        config = dict(config, rtc={"library": str(library_path("libdatachannel.dylib")), **config.get("rtc", {})})
    if not Path(config["rtc"]["library"]).is_file():
        raise FileNotFoundError("RTC library unavailable")
    if role == "client":
        from .client import client_options, client_transport, destinations
        from transport import Connection
        device, local = client_options(config)
        result.update(platform=device.platform, action_protocol=local.action_protocol,
                      native_launcher=("macos" if mac else
                                       "windows" if sys.platform == "win32" and device.platform == "windows"
                                       else "external_required"))
        if local_media:
            from client.media.av import AvEncoder
            from transport._native import check_library
            result.update(mode="local-media", devices="not_probed", network="not_probed")
            result["rtc_symbols"] = await asyncio.to_thread(check_library, config["rtc"]["library"])
            codec = AvEncoder(**config.get("encoder", {}))
            result.update(await asyncio.to_thread(codec.check_media))
            return result
        routes = destinations(config)
        route = routes[config["client"].get("deployment")]
        connection = Connection(**client_transport(config, route), model=route.model)
        if result["native_launcher"] == "windows":
            from client.platform.windows.capture.device import capture_path
            if not capture_path(config["client"].get("capture_library")).is_file():
                raise FileNotFoundError("Windows capture library unavailable")
        if mac:
            from client.platform.macos.bridge import native
            native()  # Check the capture ABI without requesting permissions or opening a device.
        if online:
            try:
                from shared.protocol.desktop import selection_error
                from shared.protocol.failures import HandshakeRejected
                catalog = await connection.inspect()
                if reason := selection_error(catalog, device.platform, local.action_protocol):
                    raise HandshakeRejected(reason)
                if route.model and catalog.defaults.model != route.model:
                    raise ValueError("unexpected desktop deployment")
                result.update(model=catalog.defaults.model, editable=catalog.editable, models=connection.models)
            finally:
                await connection.close()
        return result
    from inference.ipc import connect
    from .profiles import Profiles
    from .server import desktop_listener, model_configs, server_options, speech_policy
    policy = speech_policy(config)
    clients, _ = desktop_listener(config, policy)
    models = []
    for name, source in model_configs(config):
        opts = server_options(source)
        if not shutil.which(opts["cli"].executable):
            raise FileNotFoundError("Codex CLI unavailable")
        profiles = Profiles(opts, dict(policy, model=name), clients, connector=connect)
        if not models:
            speech = await speech_status(policy, online)
            result.update(background=bool(opts["background"]), asr_configured=bool(speech),
                          asr_status=speech)
        if online and (await profiles.health()).defaults.model != name:
            raise ValueError("unexpected model on gateway")
        models.append(name)
    if online:
        result.update(model=models[0], models=models)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("engine", "server", "client"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--online", action="store_true", help="Probe the configured downstream only")
    parser.add_argument("--local-media", action="store_true",
                        help="Load a trusted RTC library and round-trip synthetic H.264 and Opus offline")
    args = parser.parse_args()
    if args.local_media and (args.role != "client" or args.online):
        parser.error("--local-media requires offline client mode")
    if args.online and args.role == "engine":
        parser.error("Use the server probe to verify a running engine")
    try:
        data = asyncio.run(check(args.role, load(args.config, desktop=not args.local_media),
                                 online=args.online, local_media=args.local_media))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        # Do not emit config contents, paths, certificates or exception traces.
        reason = {
            "client": "Check the endpoint, desktop access mode, server identity, platform and native libraries.",
            "server": "Check the bind address, desktop access mode, model, CLI, lease and inference version.",
            "engine": "Check weights, runtime hooks, lease and exact runtime version.",
        }[args.role]
        print(json.dumps(dict(role=args.role, ok=False, error=type(exc).__name__, reason=reason)))
        raise SystemExit(1) from None
    print(json.dumps(dict(ok=True, **data)))


if __name__ == "__main__":
    main()
