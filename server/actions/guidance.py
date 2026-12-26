"""Model-facing desktop tool guidance. User-facing language is chosen separately."""


def start_menu(chord):
    return ("Win/Super/Meta and Run are unavailable. To open an app requested by the user, "
            f"use the visible Start menu or {chord} if Start is in scope. "
            "Check the new screen before entering just the app name in Start search. "
            "Use the visible app result. Never type a system command.")
