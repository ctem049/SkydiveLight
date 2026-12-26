"""Small synthetic device and session fixtures. No remote deployment."""
from client.media.av import BLOCK_NS, PcmBlock
from client.session.offer import desktop_offer
from deployment.client import client_options
from shared.protocol.desktop import DesktopProfile, WINDOWS
from tests.windows_input.fakes import Device


def audio_block(voice, origin_ns, index):
    """Keep the WAV sample clock when the producer catches up after a delayed wake."""
    data = voice[1920*index:1920*(index+1)].ljust(1920, b"\0")
    return origin_ns + index * BLOCK_NS, PcmBlock(data, index + 1)


def clicked_folder(events, bounds):
    pointer = None
    for event in events:
        if event[0] == "move":
            pointer = event[1] - bounds[0], event[2] - bounds[1]
        elif event == ("down", 1) and pointer:
            x, y = pointer
            if (130 <= x < 365 and 288 <= y < 450) or (130 <= x < 226 and 270 <= y < 320):
                return True
    return False


class Recorder(Device):
    """Bind a hit to the active device operation and its own terminal receipt."""
    def __init__(self, bounds):
        super().__init__()
        self.bounds = bounds
        self.hits = set()
        self.current_action = lambda: None

    def bind_observe(self, observations, current_action):
        self.current_action = current_action

    def down(self, key):
        super().down(key)
        if key == 1 and self.pointer and clicked_folder([("move", *self.pointer), ("down", 1)], self.bounds):
            # Timed actions overlap. Only the device thread knows who pressed the button.
            if (action := self.current_action()) is not None:
                self.hits.add((action.basis.frame.scope, action.generation, action.action_id))

    def confirmed(self, receipts):
        return [r.action_id for r in receipts if r.status == "completed" and r.ended_ns is not None
                and (r.scope, r.generation, r.action_id) in self.hits]


def fixture_offer(grant, bounds, config, window):
    options, local = client_options(config)
    if window and options.platform != "windows":
        raise ValueError("own-window requires the Windows backend")
    profile = DesktopProfile.for_device(options.platform, "window" if window else "desktop",
                                        config["client"].get("action_protocol"), timeline=options.timeline)
    offer = desktop_offer(grant, (bounds,), options, voice_receipts=True, persistent_marks=True,
                          manual_priority=local.manual_priority,
                          profile=None if profile == WINDOWS else profile)
    return options, offer
