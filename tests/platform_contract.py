"""Run the Python and independent-client contract examples without native APIs."""
import argparse
from dataclasses import replace
import json
import sys

from client.input import InputOptions
from client.input.contract import decode as bind_input
from client.input.geometry import DisplayMap, MappedBinding
from client.platform import BackendCapabilities
from client.session.offer import desktop_offer
from shared.actions.timed import Motion
from shared.events import Action, Basis, Control, FollowingAction, FrameRef, Grant, Overlay, Receipt, Scope
from shared.protocol.desktop import DesktopProfile
from shared.protocol.preferences import Preferences
from shared.wire import decode, encode

TARGETS = {"win32": "windows", "macos": "macos", "x11": "linux", "wayland": "linux"}


def extended_events(basis):
    """Unicode offsets count scalar values, not bytes or UTF-16 code units."""
    scope = basis.frame.scope
    at = basis.frame.captured_ns + 110_000_000
    chunks = ("A🌍", "好")
    text = "".join(chunks)
    for index, ending in enumerate(("commit", "cut"), start=3):
        op = f"op/{index}"
        yield Action(op, 0, basis, "type", json.dumps({"text": chunks[0]}), "begin")
        yield Action(op, 0, basis, "type", json.dumps({"text": chunks[1]}), "append", len(chunks[0]))
        yield Action(op, 0, basis, "type", "{}", ending, len(text))
        cut = ending == "cut"
        yield Receipt(scope, op, 0, "partial" if cut else "completed", at + index,
                      "cut" if cut else "", total=1, confirmed=int(not cut), uncertain=int(cut))
    payload = dict(source="annotate", uid=1, shape="arrow", points=[[200, 360], [400, 400]])
    yield Overlay(scope, "mark", "ink", json.dumps(payload), basis)
    yield Overlay(scope, "clear", "clear", "{}", basis)


def examples(backend, *, extended=False):
    platform = TARGETS[backend]
    scope = Scope("synthetic-" + backend, 1)
    frame = FrameRef(scope, 12, "example-12", 9_007_199_254_740_993, 2560, 1600)
    basis = Basis("r", 1, frame)
    source = (0, 0, frame.width, frame.height)
    native = (-1280, 0, 0, 800)
    grant = Grant(scope, video=True, audio=False, input=True, overlay=extended)
    for timed in (False, True):
        protocol = "short_js"
        options = InputOptions(platform=platform, key_holds=False, mouse_holds=False,
                               game_mode=False, type_paste=False, timeline=timed)
        profile = DesktopProfile(platform, "display", protocol, timed)
        offer = desktop_offer(grant, (source,), options, profile=profile)
        offer = replace(offer, preferences=Preferences("QWEN", "en", 1., True, "auto", 128))
        chord = ("Command_L" if platform == "macos" else "Control_L", "a")
        if timed:
            tap = Motion("tap", ("button1",), ((200, 360),))
            first = Action("op/1", 0, basis, "timeline", json.dumps({"motions": [tap.payload()]}))
            key = Motion("tap", chord, duration=35)
            second = FollowingAction("op/2", 0, basis, "timeline", json.dumps({"motions": [key.payload()]}),
                                     after=first.action_id, same_clock=True)
            actions = [first, second]
        else:
            actions = [Action("op/1", 0, basis, "key", json.dumps({"chords": [chord]}))]
        receipts = [Receipt(scope, a.action_id, 0, "completed", frame.captured_ns + 100_000_000 + i,
                            total=1, confirmed=1, uncertain=0) for i, a in enumerate(actions)]
        stop = Control(scope, 1, "revoke", changed_ns=frame.captured_ns + 200_000_000)
        events = [offer, frame, *actions, *receipts]
        if extended:
            events.extend(extended_events(basis))
        events.append(stop)
        yield dict(backend=backend, dialect=protocol, native=native, wire=[json.loads(encode(e)) for e in events])


def check(case):
    backend = case["backend"]
    profile_os = TARGETS[backend]
    events = [decode(json.dumps(record).encode()) for record in case["wire"]]
    offer, frame = events[:2]
    caps = BackendCapabilities(profile_os, backend, frozenset({"display"}),
                               frozenset({"local_stop", "manual_priority", "input", "overlay",
                                          "timed_keys", "input_ownership", "timeline"}))
    caps.validate(offer)
    profile = offer.device_profile
    if profile.dialect != case["dialect"]:
        raise ValueError("unexpected example profile")
    opts = InputOptions(platform=profile_os, timeline=profile.timeline,
                        input_ownership=offer.input_ownership, timed_keys=offer.timed_keys)
    binding = MappedBinding.from_displays(frame, offer.monitors,
                                          (DisplayMap(offer.monitors[0], tuple(case["native"])),))
    if binding.point(200, 360) != (-1180, 180) or frame.captured_ns != 9_007_199_254_740_993:
        raise ValueError("native geometry or timestamp changed")
    previous, pending, streams, cuts = None, set(), {}, set()
    for event in events[2:]:
        if isinstance(event, Action):
            if event.basis.frame != frame or frame.scope != offer.grant.scope:
                raise ValueError("wrong action basis")
            if isinstance(event, FollowingAction) and event.after != previous:
                raise ValueError("lost ordering")
            op = event.action_id
            if event.phase != "single":
                if event.name != "type" or (op in pending) == (event.phase == "begin"):
                    raise ValueError("lost text stream")
                if event.offset != streams.get(op, 0):
                    raise ValueError("wrong stream offset")
                if event.phase in ("commit", "cut"):
                    if json.loads(event.arguments_json) != {}:
                        raise ValueError("unexpected tail")
                    del streams[op]
                    if event.phase == "cut":
                        cuts.add(op)
                else:
                    step, = bind_input(event, binding, opts)
                    streams[op] = event.offset + len(step.text)
            else:
                bind_input(event, binding, opts)
            previous = op
            pending.add(op)
        elif isinstance(event, Overlay):
            if not offer.grant.overlay or event.scope != frame.scope or event.basis.frame != frame:
                raise ValueError("invalid annotation scope")
        elif isinstance(event, Receipt):
            expected = "partial" if event.action_id in cuts else "completed"
            if event.scope != frame.scope or event.status != expected or event.action_id in streams:
                raise ValueError("unexpected receipt")
            if event.action_id not in pending:
                raise ValueError("unexpected receipt identity")
            pending.remove(event.action_id)
    if pending or events[-1].kind != "revoke" or events[-1].scope != frame.scope:
        raise ValueError("missing receipt or revocation")


def vectors(backend="all", *, extended=False):
    return [case for name in TARGETS if backend in ("all", name)
            for case in examples(name, extended=extended)]


def unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate sample field")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*TARGETS, "all"), default="all")
    parser.add_argument("--extended", action="store_true", help="Include text streams, cuts and ink")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true", help="Print deterministic JSON to stdout")
    mode.add_argument("--verify", action="store_true", help="Read the client's JSON round trip on stdin")
    args = parser.parse_args()
    expected = vectors(args.backend, extended=args.extended)
    if args.export:
        print(json.dumps(expected, indent=2))
        return
    actual = json.load(sys.stdin, object_pairs_hook=unique) if args.verify else expected
    for case in actual:
        check(case)
    if args.verify and actual != json.loads(json.dumps(expected)):
        raise ValueError("sample drift: compare against --export")
    for case in actual:
        print(case["backend"], case["dialect"], "OK (synthetic only)")


if __name__ == "__main__":
    main()
