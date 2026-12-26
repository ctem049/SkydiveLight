"""skydivelight's interface language is independent of the server's session language."""

from shared.protocol.preferences import DEFAULT_LANGUAGE

LANGUAGES = ("system", "zh", "en")
PREFERENCE = "skydivelight_interface_language"


def preference(defaults):
    value = defaults.stringForKey_(PREFERENCE)
    return value if value in LANGUAGES else DEFAULT_LANGUAGE


def save_preference(defaults, value):
    if value in LANGUAGES:
        defaults.setObject_forKey_(value, PREFERENCE)
    else:
        raise ValueError("unsupported interface language")


def resolve(value, preferred):
    if value in ("zh", "en"):
        return value
    first = preferred[0] if preferred else ""
    return "zh" if first.lower().replace("_", "-").split("-")[0] == "zh" else "en"


class Interface:
    """Keep the latest text for each AppKit setter so switching never resets a control."""

    def __init__(self, language):
        self.language = language
        self._bindings = {}

    def __call__(self, zh, en):
        return zh if self.language == "zh" else en

    def bind(self, setter, zh, en=None):
        if en is None:
            en = zh
        self._bindings[setter] = zh, en
        setter(self(zh, en))

    def switch(self, language):
        self.language = language
        for setter, labels in self._bindings.items():
            setter(self(*labels))
