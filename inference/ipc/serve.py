"""Resource lifecycle shared by the standalone engine and deployment CLI."""
import asyncio
from contextlib import AsyncExitStack
import json
from pathlib import Path
import signal

from ..api import SessionOptions
from .identity import fingerprint, require_identity, runtime_digest
from .resident import Resident


async def serve(model, weights, version, lease, options, *, path=None, network=None,
                stop=None, loader=None):
    require_identity(lease, version)
    if path is None and network is None:
        raise ValueError("at least one engine listener required")
    if loader is None:
        from ..vllm_backend.engine import VLLM
        loader = VLLM.load
    options = dict(options)
    defaults = SessionOptions(**options.pop("sampling", {}))
    backend = await loader(model, Path(weights), version=version, **options)
    try:
        if stop is None:
            stop = asyncio.Event()
            for sig in (signal.SIGTERM, signal.SIGINT):
                asyncio.get_running_loop().add_signal_handler(sig, stop.set)
        resident = Resident(backend, lease=lease, version=version, defaults=defaults)
        async with AsyncExitStack() as stack:
            if path is not None:
                await stack.enter_async_context(resident.listen(path))
            endpoint = {}
            if isinstance(network, tuple):
                await stack.enter_async_context(resident.listen_tls(*network))
                endpoint["tls"] = network[:2]
            elif network is not None:
                stack.push_async_callback(resident.close)
                await stack.enter_async_context(network.listen(resident.accept_network))
                endpoint["tls" if network.tls_required else "tcp"] = (network.host, network.port)
            runtime = getattr(backend, "runtime", {})
            print(json.dumps(dict(model=model.value, socket=str(path) if path else None,
                                  **endpoint, ranks=backend.ranks,
                                  version=version, digest=fingerprint(), runtime=runtime,
                                  runtime_digest=runtime_digest(runtime))), flush=True)
            await stop.wait()
    finally:
        backend.close()
