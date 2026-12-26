"""Canonical desktop keys. Native codes and keyboard layout stay on the device."""
import re

# Canonical physical keys for the authorized desktop. Aliases cannot add keys.
# F8/F9/F10 remain under exclusive user control.
DESKTOP_KEYS = frozenset(
    "Tab Return BackSpace Control_L Alt_L Shift_L Escape space Left Right Up Down "
    "Home End Delete Insert Page_Up Page_Down Control_R Alt_R Shift_R "
    "KP_Enter KP_Add KP_Subtract KP_Multiply KP_Divide".split()
) | frozenset("abcdefghijklmnopqrstuvwxyz0123456789") | {
    f"F{i}" for i in (1, 2, 3, 4, 5, 6, 7, 11, 12)
}
_KEYS = {key.lower(): key for key in DESKTOP_KEYS}
_KEYS.update(dict(ctrl="Control_L", control="Control_L", ctrl_l="Control_L",
                  ctrl_r="Control_R", shift="Shift_L", alt="Alt_L",
                  enter="Return", esc="Escape", back_space="BackSpace", back="BackSpace",
                  ins="Insert", pageup="Page_Up", pagedown="Page_Down", pgdown="Page_Down",
                  pgup="Page_Up", pgdn="Page_Down", prior="Page_Up", next="Page_Down"))
_KEYS["del"] = "Delete"
MAC_MODIFIERS = frozenset(("Command_L", "Command_R"))
MODIFIERS = frozenset("Control_L Alt_L Shift_L Control_R Alt_R Shift_R".split())
ALL_MODIFIERS = MODIFIERS | MAC_MODIFIERS
# Physical positions have stable names on the wire. Backends advertise only
# positions they can map on the active layout. A glyph is never a key code.
PUNCTUATION = dict(zip(",.`[]-=/;'\\", (
    "comma", "period", "grave", "bracketleft", "bracketright", "minus",
    "equal", "slash", "semicolon", "apostrophe", "backslash"), strict=True))
EXTRA_KEYS = frozenset(PUNCTUATION.values())


def check_extra_keys(keys):
    if (type(keys) is not tuple or any(type(k) is not str or k not in EXTRA_KEYS for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("invalid extended physical key list")


_MAC = dict(cmd="Command_L", command="Command_L", cmd_l="Command_L", command_l="Command_L",
            cmd_r="Command_R", command_r="Command_R", option="Alt_L", opt="Alt_L",
            option_l="Alt_L", option_r="Alt_R", cmdright="Command_R", cmdleft="Command_L")


def _aliases():
    aliases = {}
    for direction in ("Left", "Right", "Up", "Down"):
        token = direction.lower()
        aliases["arrow" + token] = aliases[token + "arrow"] = direction
    for side, suffix in (("left", "L"), ("right", "R")):
        for name, key in (("ctrl", "Control"), ("control", "Control"),
                          ("alt", "Alt"), ("shift", "Shift")):
            for prefix in (side, side[0]):
                aliases[prefix + name] = aliases[name + prefix] = f"{key}_{suffix}"
    aliases.update(spacebar="space", rmenu="Alt_R", lmenu="Alt_L", altgr="Alt_R")
    pad = {"return": "Enter", "enter": "Enter", "add": "Add", "plus": "Add",
           "subtract": "Subtract", "minus": "Subtract", "multiply": "Multiply",
           "times": "Multiply", "divide": "Divide"}
    for name, key in pad.items():
        for prefix in ("numpad", "kp", "num"):
            aliases[prefix + name] = "KP_" + key
    return aliases


_ALIASES_BY_KEY = _aliases()


def canonical_key(token, platform="windows"):
    if token in PUNCTUATION:
        return PUNCTUATION[token]
    if token.lower() in EXTRA_KEYS:
        return token.lower()
    if platform == "macos" and token.lower() in _MAC:
        return _MAC[token.lower()]
    if token.lower() == "vk_menu":
        return "Alt_L"
    name = token.lower().removeprefix("vk_")
    if re.fullmatch("[a-z0-9]", name):
        return token if len(token) == 1 else name
    if token.lower().startswith("vk_") and name in ("add", "subtract", "multiply", "divide"):
        return _KEYS["kp_" + name]
    return _KEYS.get(name) or _ALIASES_BY_KEY.get(name.replace("_", "").replace("-", ""))


def allowed_keys(platform, extra_keys=()):
    check_extra_keys(extra_keys)
    base = DESKTOP_KEYS | MAC_MODIFIERS if platform == "macos" else DESKTOP_KEYS
    return base.union(extra_keys)


def check_holds(timed_keys, input_ownership, key_holds, mouse_holds):
    if key_holds and not (timed_keys and input_ownership):
        raise ValueError("key holds require ownership and timed keys")
    if mouse_holds and not key_holds:
        raise ValueError("mouse holds require key holds")


def guard_shortcut(held, keys):
    active = set(held) | keys
    alt = {"Alt_L", "Alt_R"}
    ctrl = {"Control_L", "Control_R"}
    if active & alt and (("F2" in active and keys & (alt | {"F2"}))
                         or (active & ctrl and "t" in active and keys & (alt | ctrl | {"t"}))):
        raise ValueError("protected shortcut")
    if active & MAC_MODIFIERS and "space" in active and keys & (MAC_MODIFIERS | {"space"}):
        raise ValueError("protected launcher shortcut")
