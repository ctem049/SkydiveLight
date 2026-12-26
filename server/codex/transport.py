"""Ephemeral, loopback-only Responses provider for a single Codex CLI process."""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import secrets
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class CLI:
    executable: str = "codex"
    catalog: Path | None = None
    # The CLI bookkeeping identity is separate from the actual inference model.
    alias: str = "Qwen/Qwen4-35B-A3B"
    timeout: float = 60
    max_request_bytes: int = 64 * 1024 * 1024
    context_window: int = 1 << 20
    auto_compact_token_limit: int = 850_000

    def with_catalog(self, home):
        """Keep tool accounting on the long-context profile, independent of inference."""
        if self.catalog is not None:
            return self
        size, limit = self.context_window, self.auto_compact_token_limit
        if type(size) is not int or type(limit) is not int or not 0 < limit <= size:
            raise ValueError("invalid CLI context limits")
        row = dict(slug=self.alias, display_name="skydivelight local receipts",
                   default_reasoning_level="low",
                   supported_reasoning_levels=[dict(effort="low", description="Local receipts")],
                   shell_type="unified_exec", visibility="list", supported_in_api=True, priority=1,
                   base_instructions="Track local tool receipts.", support_verbosity=False,
                   truncation_policy=dict(mode="bytes", limit=10000),
                   context_window=size, max_context_window=size, auto_compact_token_limit=limit,
                   effective_context_window_percent=95, experimental_supported_tools=[],
                   input_modalities=["text", "image"])
        catalog = home / "receipt-model.json"
        catalog.write_text(json.dumps(dict(models=[row])), encoding="utf8")
        return replace(self, catalog=catalog)


def configuration(settings, url):
    catalog = (f"model_catalog_json = {json.dumps(str(settings.catalog.resolve()))}\n"
               if settings.catalog else "")
    return catalog + f"""model_provider = "skydivelight"
model = {json.dumps(settings.alias)}
model_reasoning_effort = "low"
approval_policy = "never"
sandbox_mode = "read-only"
check_for_update_on_startup = false
[analytics]
enabled = false
[model_providers.skydivelight]
name = "skydivelight"
wire_api = "responses"
base_url = "{url}/v1"
requires_openai_auth = false
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 510000
[mcp_servers.skydivelight]
command = {json.dumps(sys.executable)}
args = {json.dumps(["-I", "-B", str(Path(__file__).with_name("mcp.py").resolve()), url + "/mcp"])}
tool_timeout_sec = 260
required = true
[mcp_servers.skydivelight.tools.desktop]
approval_mode = "approve"
"""


def environment(home):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "LANG")
           if k in os.environ}
    env.update({k: str(home) for k in ("HOME", "CODEX_HOME", "USERPROFILE",
                                      "LOCALAPPDATA", "APPDATA")})
    env.update({k: str(home.parent / "temp") for k in ("TMPDIR", "TEMP", "TMP")})
    env.update(PATH=os.defpath, NO_PROXY="127.0.0.1,localhost", RUST_LOG="error")
    return env


@dataclass
class Request:
    kind: str
    data: dict
    response: asyncio.Future

    def answer(self, body: bytes):
        if self.response.done():
            raise ConnectionError("closed or duplicate CLI request")
        self.response.set_result(body)


class Provider:
    def __init__(self, settings):
        self.settings = settings
        self.path = "/" + secrets.token_hex(24)
        self.requests = asyncio.Queue(maxsize=2)
        self.connections = set()
        self.closing = False

    async def handle(self, reader, writer):
        """Accept only single, length-delimited POSTs on this session's two paths."""
        task = asyncio.current_task()
        self.connections.add(task)
        try:
            if self.closing:
                return
            async with asyncio.timeout(self.settings.timeout):
                headers = (await reader.readuntil(b"\r\n\r\n")).decode("latin1").split("\r\n")
                method, path, _ = headers[0].split()
                kind = {self.path + "/v1/responses": "responses", self.path + "/mcp": "mcp"}.get(path)
                lengths = [line.partition(":")[2] for line in headers[1:]
                           if line.partition(":")[0].lower() == "content-length"]
                if method != "POST" or not kind or len(lengths) != 1:
                    raise ValueError
                size = int(lengths[0])
                if not 0 < size <= self.settings.max_request_bytes:
                    raise ValueError
                body = json.loads(await reader.readexactly(size))
                if not isinstance(body, dict):
                    raise ValueError
                req = Request(kind, body, asyncio.get_running_loop().create_future())
                self.requests.put_nowait(req)
            data = await req.response
            mime = "text/event-stream" if kind == "responses" else "application/json"
            header = (f"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\n"
                      f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n")
            writer.write(header.encode() + data)
            await writer.drain()
        except (ValueError, EOFError, asyncio.LimitOverrunError, asyncio.QueueFull, TimeoutError):
            writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
        except ConnectionError:
            pass
        finally:
            writer.close()
            self.connections.discard(task)

    async def receive(self, kind):
        read = asyncio.create_task(self.requests.get())
        try:
            async with asyncio.timeout(self.settings.timeout):
                await asyncio.wait((read, self.exited), return_when=asyncio.FIRST_COMPLETED)
                if not read.done():
                    raise ConnectionError(f"Codex exited before {kind} ({self.exited.result()})")
                req = read.result()
                if req.kind != kind:
                    raise ValueError(f"expected CLI {kind}, received {req.kind}")
                return req
        finally:
            read.cancel()
            await asyncio.gather(read, return_exceptions=True)


async def _stop(process, provider):
    """Reap the CLI even when revoke races with a normal segment close."""
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
    try:
        await asyncio.wait_for(asyncio.shield(provider.exited), 3)
    except TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await provider.exited
    if os.name == "nt":
        # stdio MCP exits on EOF after its parent exits.
        await asyncio.sleep(0.25)


@asynccontextmanager
async def connect(settings: CLI, instruction: str):
    executable = which(settings.executable)
    if not executable:
        raise FileNotFoundError("Codex CLI executable is required")
    if not instruction.strip():
        raise ValueError("missing user instruction")
    provider = Provider(settings)
    with TemporaryDirectory(prefix="skydivelight-cli-") as tmp:
        home = Path(tmp) / "home"
        home.mkdir()
        (Path(tmp) / "temp").mkdir()
        work = Path(tmp) / "empty"
        work.mkdir()
        async with await asyncio.start_server(provider.handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}{provider.path}"
            config = configuration(settings.with_catalog(home), url)
            (home / "config.toml").write_text(config, encoding="utf8")
            process = await asyncio.create_subprocess_exec(
                executable, "exec", "--ephemeral", "--skip-git-repo-check", "--json", "--", "-",
                cwd=work, env=environment(home), stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            provider.exited = asyncio.create_task(process.wait())
            try:
                process.stdin.write(instruction.encode("utf8"))
                await process.stdin.drain()
                process.stdin.close()
                yield provider
            finally:
                provider.closing = True
                server.close()
                # A pending Responses request has no more producer. Cancel it before
                # the first await, otherwise Server.wait_closed can wait on it forever.
                tasks = tuple(provider.connections)
                for task in tasks:
                    task.cancel()
                cleanup = asyncio.gather(_stop(process, provider),
                                         asyncio.gather(*tasks, return_exceptions=True))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
