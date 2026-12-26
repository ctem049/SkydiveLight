"""Render provisional speech against a confirmed model-visible prefix."""

import json

from . import Transcript


def valid_live(item: Transcript) -> bool:
    # Empty provisional updates withdraw an earlier preview. Silence is not a final.
    value = item.text
    if not isinstance(value, str) or item.kind not in ("draft", "correction", "final"):
        return False
    if not value:
        return item.kind != "final"
    return bool(value.strip()) and len(value) <= 2000 and value.isprintable()


def speech_text(item: Transcript, base: Transcript | None) -> str:
    uid = item.utterance_id
    title = f"[Live speech {uid} v{item.revision}. Full replacement."
    value = item.text.strip()
    if item.kind == "final":
        return f"{title} User speech, final. End of speech] {value}"
    if not value:
        return f"{title} Previous partial withdrawn. Await more speech.]"
    if (item.kind == "draft" and base and base.utterance_id == uid and base.kind != "final"
            and base.text.strip() and value.startswith(base.text.strip())
            and len(value) > len(base.text.strip())):
        suffix = json.dumps(value[len(base.text.strip()):], ensure_ascii=False)
        return (f"[Live speech {uid}. Append to preceding draft. Provisional. "
                f"Avoid irreversible actions based on partial speech.] {suffix} (to be continued)")
    quoted = json.dumps(value, ensure_ascii=False)
    return (f"{title} Provisional. Check for a new request or correction. Avoid irreversible actions "
            f"based on partial speech.] {quoted} (to be continued)")
