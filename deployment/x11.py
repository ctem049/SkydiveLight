"""Headless Linux client for one local, explicitly allocated X11 display."""
import argparse
import asyncio
from pathlib import Path
import signal
import socket
import sys
from uuid import uuid4

from client.defaults import WARM_CHECK
from client.media.av import AvEncoder
from client.platform.linux.backend import X11Backend
from client.platform.linux.capture import VirtualAudio
from client.platform.linux.owner import Allocation, Target
from client.session.headless import HeadlessSelection
from client.session.options import DEFAULT_CHOICES, DevicePolicy, SessionCallbacks
from shared.actions.dialects import SHORT_JS
from shared.events import Grant, Scope
from shared.protocol.desktop import DesktopProfile
from .client import launch_headless
from .config import load


def selection(config, target, model):
    app = config["client"]
    if app.get("platform") != "linux" or app.get("target") != "display":
        raise ValueError("expected explicit Linux display")
    if app.get("manual_priority", DEFAULT_CHOICES.manual_priority) is not False or app.get("microphone") is not None:
        raise PermissionError("exclusive X11 allocation with no host microphone required")
    policy = DevicePolicy.from_config(config)
    protocol = SHORT_JS.name
    options = policy.select(protocol)
    if options.type_paste or options.extra_keys:
        raise ValueError("accelerated paste and extra layout keys are unavailable")
    profile = DesktopProfile("linux", "display", protocol, options.timeline)
    return HeadlessSelection(model=model, language=app.get("language"), profile=profile, monitors=(target.rect,), options=options,
                             transport=app.get("transport", DEFAULT_CHOICES.transport),
                             warm_check=app.get("warm_check", WARM_CHECK))


async def run(config, target: Target, control_fd: int, grant: Grant, *, model: str,
              audio=None, shared=True, callbacks=SessionCallbacks()):
    """The owner retains its read descriptor and any PCM socket. No implicit device selection."""
    if sys.platform != "linux":
        raise RuntimeError("X11 launcher requires Linux")
    choice = selection(config, target, model)
    encoder = AvEncoder(**config.get("encoder", {}))
    with Allocation(target, control_fd) as owner:
        backend = X11Backend(owner, grant, choice, encoder=encoder, audio=audio, shared=shared)
        return await launch_headless(config, grant, backend, selection=choice, callbacks=callbacks)


async def _launch(args, config=None):
    if sys.platform != "linux":
        raise RuntimeError("X11 launcher requires Linux")
    target = Target(args.display, args.width, args.height)
    if config is None:
        config = load(args.config)
    grant = Grant(Scope(uuid4().hex, 0), video=args.share_video, input=args.allow_input,
                  audio=args.virtual_audio_fd is not None, overlay=False)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        if grant.audio:
            with socket.socket(fileno=args.virtual_audio_fd) as sock:
                return await run(config, target, args.control_fd, grant, model=args.model,
                                 audio=VirtualAudio(sock), shared=not args.no_shm)
        return await run(config, target, args.control_fd, grant, model=args.model, shared=not args.no_shm)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--display", required=True, help="local display allocated by the owner")
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--control-fd", required=True, type=int, help="dedicated read pipe, stop on byte or EOF")
    parser.add_argument("--share-video", required=True, action="store_true", help="grant this display once")
    parser.add_argument("--allow-input", action="store_true", help="grant keyboard and pointer once")
    parser.add_argument("--virtual-audio-fd", type=int, help="grant a local PCM datagram feed once")
    parser.add_argument("--no-shm", action="store_true", help="force X11 GetImage")
    asyncio.run(_launch(parser.parse_args()))


if __name__ == "__main__":
    main()
