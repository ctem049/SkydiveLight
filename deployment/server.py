"""Host the desktop Harness with an independently managed inference endpoint."""
import asyncio
from contextlib import AsyncExitStack
import logging
from pathlib import Path
import ssl

from shared.protocol.failures import HandshakeRejected, Rejection
from shared.protocol.preferences import DEFAULT_LANGUAGE

from .addresses import endpoint
from .common import arguments, transport
from .profiles import DESKTOP_SUPPORT
from transport import listen


def engine_target(section, model):
    from inference.ipc import Target
    from server.harness.live import REQUIRED_CAPABILITIES
    allowed = {"url", "socket", "lease", "version", "rank", "ranks", "runtime_digest",
               "artifact_digest", "transfer", "ca", "certificate", "key", "server_name"}
    if unknown := section.keys() - allowed:
        raise ValueError(f"unknown inference settings: {sorted(unknown)}")
    pin = {}
    if "artifact_digest" in section:
        pin["digest"] = section["artifact_digest"]
    from .services import deployment_lease
    path = endpoint(section)
    lease = deployment_lease(section, path, section.get("version"))
    return Target(path=path, lease=lease, model=model.value,
                  version=section["version"], rank=section["rank"], ranks=section.get("ranks"),
                  transfer=section.get("transfer", "auto"), **pin,
                  runtime_digest=section.get("runtime_digest"),
                  required=("history_resume", *REQUIRED_CAPABILITIES))


async def serve_peer(offer, peer, *, settings, foreground, background, cli, scale, speech,
                     connector=None, interpolation="BILINEAR"):
    from .live import Endpoint
    from .resident import open_live
    from server.media.av import Receiver

    async with AsyncExitStack() as stack:
        stack.push_async_callback(peer.close)
        endpoint = Endpoint.from_offer(offer, scale=scale)
        if offer.grant.audio and speech is None:
            raise ValueError("no speech service for authorized audio")
        if offer.transport == "canvas" and scale == "fixed":
            interpolation = "LANCZOS"
        receiver = Receiver(offer.grant, peer, endpoint.display, interpolation=interpolation,
                            transport=offer.transport)
        options = {} if connector is None else {"connector": connector}
        async with open_live(offer.grant, settings, endpoint, foreground=foreground,
                             background=background, decode=receiver.decode, cli=cli,
                             **options) as session:
            # Ownership passes to LiveRuntime. It closes the peer before releasing the engines.
            stack.pop_all()
            await session.serve(receiver, speech)


def server_options(config):
    from .live import Settings
    from inference.api import SessionOptions
    from inference.models import Model
    from server.codex.transport import CLI
    from server.memory.window import LongContext
    from server.observation.live import Cadence

    app = config["server"]
    model = Model[app["model"]]
    sampling = dict(config.get("sampling", {}))
    if "memory" in config and "background" not in config:
        raise ValueError("[memory] requires [background]")
    names = sampling.get("stream_names", ())
    if not isinstance(names, (tuple, list)) or any(name != "js" for name in names):
        raise ValueError('[sampling].stream_names must be an array, e.g. ["js"]')
    observation = config.get("observation", {})
    settings = Settings(model, Cadence(**observation), language=app.get("language", DEFAULT_LANGUAGE),
                        early_voice=app.get("early_voice", True),
                        sampling=SessionOptions(**sampling), recent_results=app.get("recent_results", 1),
                        video_timeout=app.get("video_timeout", 3.), media_reports=True,
                        continuous_task=app.get("continuous_task", True),
                        memory=LongContext(**config.get("memory", {})) if "background" in config else None)
    if "show_progress" in app:
        from dataclasses import replace
        settings = replace(settings, actions=replace(settings.actions, show_progress=app["show_progress"]))
    cli = CLI(**config["cli"])
    if settings.memory and settings.memory.limit > cli.context_window:
        raise ValueError("configured memory exceeds the CLI context")
    return dict(settings=settings, scale=app.get("scale", "auto"), cli=cli,
                interpolation=app.get("interpolation", "BILINEAR"),
                foreground=engine_target(config["foreground"], model),
                background=engine_target(config["background"], model) if settings.memory else None)


def rejection(app, allowed, cert, offer):
    if cert not in allowed:
        return Rejection.DENIED
    grant = offer.grant
    profile = offer.device_profile
    if profile.dialect not in DESKTOP_SUPPORT.action_protocols:
        return Rejection.ACTIONS
    if (not grant.video or grant.input and app.get("allow_input") is not True
            or grant.overlay and app.get("allow_overlay") is not True):
        return Rejection.DENIED
    if grant.audio and not (app.get("asr_socket") or app.get("recognizer")):
        return Rejection.AUDIO
    return None


def permits(app, allowed, cert, offer):
    return rejection(app, allowed, cert, offer) is None


def failure_sites(error):
    """Group leaf failures by code location without recording arguments or paths."""
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from failure_sites(child)
        return
    trace = error.__traceback__
    while trace and trace.tb_next:
        trace = trace.tb_next
    kind = type(error).__name__
    if not trace:
        yield kind
        return
    code = trace.tb_frame.f_code
    yield f"{kind}@{Path(code.co_filename).name}:{trace.tb_lineno}/{code.co_name}"


def allowed_clients(app):
    allowed = {ssl.PEM_cert_to_DER_cert(Path(p).read_text(encoding="ascii"))
               for p in app["client_certificates"]}
    if not allowed:
        raise ValueError("no authorized clients")
    return allowed


def model_configs(config):
    """Alternate engines share this server's desktop ACL, network and ASR policy."""
    primary = config["server"]["model"]
    yield primary, config
    for name, variant in config.get("models", {}).items():
        if name == primary or "foreground" not in variant:
            raise ValueError("each additional model needs a distinct name and foreground")
        yield name, dict(variant, server=dict(config["server"], model=name),
                         cli=variant.get("cli", config["cli"]))


def model_handlers(config, app, allowed, connector):
    from server.runtime.audio import DecodedPCM
    from server.speech.asr import SocketRecognizer

    options = server_options(config)
    from .profiles import Profiles
    profiles = Profiles(options, app, allowed, connector=connector)

    async def inspect(cert, *, refresh=False):
        if cert not in allowed:
            raise HandshakeRejected(Rejection.DENIED)
        try:
            return await profiles.probe(cert, refresh=refresh)
        except Exception as exc:
            raise HandshakeRejected(Rejection.UNAVAILABLE) from exc

    async def authorize(cert, offer):
        if reason := rejection(app, allowed, cert, offer):
            raise HandshakeRejected(reason)
        await inspect(cert, refresh=True)
        try:
            profiles.validate(offer)
        except HandshakeRejected:
            raise
        except PermissionError as exc:
            reason = Rejection.AUDIO if offer.grant.audio and not profiles.audio_available() else Rejection.SETTINGS
            raise HandshakeRejected(reason) from exc
        except ValueError as exc:
            raise HandshakeRejected(Rejection.GEOMETRY) from exc
        return True

    async def handle(offer, peer, speech_settings):
        try:
            async with AsyncExitStack() as pending:
                pending.push_async_callback(peer.close)
                speech = None
                if offer.grant.audio:
                    path, connect = profiles.speech_endpoint(offer)
                    speech = DecodedPCM(SocketRecognizer(
                        offer.grant.scope, path=path, settings=speech_settings, connect=connect))
                options = profiles.resolve(offer)
                pending.pop_all()  # serve_peer now owns startup failures as well.
                await serve_peer(offer, peer, **options, speech=speech)
        except Exception as exc:
            logging.error("Desktop session ended (%s)", ", ".join(dict.fromkeys(failure_sites(exc))))

    return inspect, authorize, handle


def desktop_listener(config, app):
    """Server startup and offline diagnostics must resolve the very same policy."""
    from .access import external_listener, trusted_listener
    if config.get("access", {}).get("mode") == "external":
        return external_listener(config)
    if config.get("_trusted"):
        return trusted_listener(config)
    return allowed_clients(app), transport(config, client=False)


async def host(config):
    from inference.ipc import connect as resident_connect
    from server.speech.asr import SpeechSettings

    app = speech_policy(config)
    speech_settings = SpeechSettings(**config.get("speech", {}))
    allowed, network = desktop_listener(config, app)
    handlers = {name: model_handlers(source, dict(app, model=name), allowed, resident_connect)
                for name, source in model_configs(config)}
    primary = app["model"]
    routes = {name: pair[:2] for name, pair in handlers.items()} if len(handlers) > 1 else None
    inspect, authorize, _ = handlers[primary]
    listener = await listen(**network, authorize=authorize, inspect=inspect,
                            routes=routes, permitted=allowed)
    async with AsyncExitStack() as stack, asyncio.TaskGroup() as tasks:
        stack.push_async_callback(listener.close)
        print("ready server", flush=True)
        while True:
            offer, peer = await listener.accept()
            handle = handlers[peer.deployment_model or primary][2]
            tasks.create_task(handle(offer, peer, speech_settings))


def speech_policy(config):
    app = dict(config["server"])
    for table, remote in (("asr", "recognizer"), ("asr_en", "recognizer_en")):
        key = table + "_socket"
        if key in app or remote in app:
            raise ValueError(f"use [{table}].url")
        if table not in config:
            continue
        section = config[table]
        if (not isinstance(section, dict) or "url" not in section
                or section.keys() - {"url", "ca", "certificate", "key", "server_name"}):
            raise ValueError(f"expected [{table}].url and optional TLS settings")
        target = endpoint(config[table], "asr")
        if isinstance(target, Path):
            app[key] = str(target)
        else:
            app[remote] = target
    if "asr_en_socket" in app or "recognizer_en" in app:
        if not ((app.get("asr_en_socket") or app.get("recognizer_en"))
                and (app.get("asr_socket") or app.get("recognizer"))):
            raise ValueError("English speech routing requires both speech endpoints")
    return app


def main():
    _, config, _ = arguments("server")
    asyncio.run(host(config))


if __name__ == "__main__":
    main()
