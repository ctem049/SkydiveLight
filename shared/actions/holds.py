"""Ordinary input has identical edge rules for predicted and actual held controls."""
from .capabilities import InputCapabilities
from .commands import Command, Control, Keys, Pointer
from .keys import ALL_MODIFIERS, guard_shortcut


def _paired(steps, index, step):
    if index + 1 == len(steps):
        return False
    other = steps[index + 1]
    return other.name == "keyup" and not other.batch_start and other.edge == step.edge


def transitions(steps: tuple[Command, ...], held, policy: InputCapabilities,
                *, uncertain=frozenset()) -> dict[Control, bool]:
    """Dry run the complete ordinary sequence. No mutation, timers or device calls."""
    if any(type(k) is int or k in ALL_MODIFIERS for k in uncertain):
        if any(step.name not in ("keyup", "mouseup") for step in steps):
            raise ValueError("uncertain modifier or button state")
    active, added, changes = set(held), set(), {}
    modifiers = ALL_MODIFIERS if policy.timed_keys else {
        "Alt_L", "Control_L", "Shift_L", "Command_L", "Command_R"}
    for i, step in enumerate(steps):
        if step.batch_start and added and not policy.mouse_holds:
            raise ValueError("release before batch boundary")
        if isinstance(step, Keys):
            groups = step.chords
        elif isinstance(step, Pointer) and step.button is not None:
            groups = ((step.button,),)
        else:
            continue
        release = step.name in ("keyup", "mouseup")
        for group in groups:
            keys = set(group)
            conflict = keys - active if release else keys & active
            if conflict or keys & uncertain:
                raise ValueError("conflicting or uncertain hold")
            if not release:
                guard_shortcut(active | uncertain, keys)
        key = step.edge
        if key is None:
            continue
        if step.name == "keydown" and not policy.key_holds and key not in modifiers:
            if not policy.timed_keys or active or not _paired(steps, i, step):
                raise ValueError("ordinary key requires a timed tap")
        changes[key] = not release
        if release:
            active.remove(key)
            added.discard(key)
        else:
            active.add(key)
            added.add(key)
    if any(not (policy.key_holds if isinstance(k, str) else policy.mouse_holds) for k in added):
        raise ValueError("unbalanced hold")
    return changes
