"""Recording device for CPU-only integration. No OS libraries are loaded."""

from client.input import InputOptions, Refused


# Devices that do not advertise the optional input capabilities.
BASIC_INPUT = InputOptions(timed_keys=False, input_ownership=False, key_holds=False, mouse_holds=False,
                           type_paste=False, game_mode=False, timeline=False)


class Device:
    def __init__(self):
        self.events = []
        self.focus = 1
        self.valid = True
        self.accept_paste = False
        self.pointer = None

    def check(self, monitors, kind, point=None):
        if not self.valid:
            raise Refused
        if self.pointer is None:
            self.pointer = monitors[0][:2]
        return self.focus

    def cursor(self):
        return self.pointer

    def down(self, key):
        self.events.append(("down", key))

    def up(self, key):
        self.events.append(("up", key))

    def move(self, x, y):
        self.pointer = x, y
        self.events.append(("move", x, y))

    def scroll(self, direction):
        self.events.append(("scroll", direction))

    def text(self, char):
        self.events.append(("text", char))

    def paste(self, text, guard):
        if not self.accept_paste:
            return False
        guard()
        self.events.append(("paste", text))
        return True
