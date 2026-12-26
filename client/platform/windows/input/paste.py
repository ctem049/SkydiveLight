"""Optional, narrowly targeted Windows paste. Never retry an ambiguous shortcut."""

from time import sleep

from client.input.contract import Refusal, Refused, Uncertain
from .packets import VK, edge


def attempt(board, text, guard, deliver=None):
    guard()
    token = board.stage(text)
    if token is None:
        return False

    def ready():
        guard()
        if not board.owns(token):
            raise Uncertain

    try:
        ready()
        if deliver is None:
            board.deliver()
        else:
            deliver(ready)
        if not board.owns(token):
            raise Uncertain
    finally:
        board.restore(token)
    return True


def method(name):
    """Do not map an arbitrary foreground app's Ctrl+V to an assumed paste."""
    name = name.lower()
    if name in ("edit", "richedit", "richedit20a", "richedit20w", "richedit50a",
                "richedit50w", "richeditd2d", "richeditd2dpt", "richedit60w"):
        return "message"
    if (name in ("chrome_renderwidgethosthwnd", "mozillawindowclass",
                 "internet explorer_server", "scintilla")
            or name.startswith("chrome_widgetwin_") and name.removeprefix("chrome_widgetwin_").isdigit()):
        return "shortcut"
    return None


def shortcut(device, guard):
    api = device.api
    ctrl, ctrl_up = edge("Control_L", api.scan(VK["Control_L"]), device.mapping)
    v, v_up = edge("v", api.scan(VK["v"]), device.mapping)
    # Submit one contiguous input block. Never send the second half to another target.
    if api.busy(VK["v"]):
        raise Refused(Refusal.KEY_BUSY)
    device.strokes(ctrl, v, v_up, ctrl_up, ready=guard)
    # SendInput queues events. Retain the data briefly for asynchronous paste readers.
    # This is not an application acknowledgment or proof of visible text.
    sleep(device.paste_read_ms / 1000)
    try:
        guard()
    except Exception:
        raise Uncertain from None


def paste(device, text, guard, focus):
    api = device.api
    route = method(api.class_name(focus))
    if not route or api.busy(VK["v"]) and route == "shortcut":
        return False

    def checked():
        guard()
        foreground, _, _, current, capture = api.focus()
        if (current != focus or capture or api.top(focus) != foreground
                or method(api.class_name(focus)) != route):
            raise Refused(Refusal.FOCUS_SCOPE)
        device.authorize()

    def deliver(ready):
        if route == "message":
            def permit():
                ready()
                device.authorize()

            device.paste_message(focus, permit)
        else:
            shortcut(device, ready)

    with api.clipboard() as board:
        board.before_replace = checked
        return attempt(board, text, checked, deliver)
