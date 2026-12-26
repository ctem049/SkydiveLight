"""Local preferences on disk. Never store session grants or open network connections."""
from dataclasses import fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from shared.protocol.preferences import EDITABLE, LANGUAGES, MODELS, valid_model_id


def _load(path):
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path, values):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Concurrent app instances must never share a temporary file.
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(values, stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def restore_choices(defaults, edits, *, check=None):
    """Batch saved choices. Salvage valid fields on corruption or stricter route limits."""
    def apply(base, values):
        candidate = replace(base, **values)
        return check(candidate) if check else candidate

    if not edits:
        return defaults, edits
    rejected = (PermissionError,) if check else (TypeError, ValueError, OverflowError)
    try:
        return apply(defaults, edits), edits
    except rejected:
        pass
    current, valid = defaults, {}
    for key, value in edits.items():
        try:
            current = apply(current, {key: value})
        except rejected:
            continue
        valid[key] = value
    return current, valid


def _model_overrides(path, defaults):
    """Read only portable, well-typed choices. Apply each route's limits separately."""
    data = _load(path)
    edits = {key: data[key] for key in EDITABLE if key not in ("language", "stream_type")
             and data.get(key) is not None}
    return restore_choices(defaults, edits)[1]


def _default_settings():
    base = Path(os.getenv("LOCALAPPDATA", Path.home()))
    return base / "skydivelight" / "settings"


class ProfileStore:
    def __init__(self, directory):
        self.directory = Path(directory) if directory else _default_settings()
        self.local_path = self.directory / "public-local.json"

    def read_local(self, local, language, *, visible=None, configured_game=False):
        data = _load(self.local_path)
        if data.get("language") in LANGUAGES:
            language = data["language"]
        edits = {f.name: data[f.name] for f in fields(local) if f.name in data
                 and (visible is None or f.name in visible)
                 and not (configured_game and f.name == "game_mode")}
        local, _ = restore_choices(local, edits)
        return local, language

    def save_choices(self, local_edits, selected, overrides, changes):
        """Persist only user edits. Keep in-memory edits even if writing fails."""
        edited = changes.keys() - {"language"}
        for key in edited:
            if changes[key] is None:
                overrides.pop(key, None)
            else:
                overrides[key] = changes[key]
        if local_edits:
            _save(self.local_path, _load(self.local_path) | local_edits)
        if edited:
            self.save_model(selected.model, overrides)

    def model_path(self, model):
        if not valid_model_id(model):
            raise ValueError("invalid model identity")
        name = model if model in MODELS else "model-" + model
        return self.directory / (name + ".json")

    def read_model(self, defaults):
        return _model_overrides(self.model_path(defaults.model), defaults)

    def save_model(self, model, overrides):
        _save(self.model_path(model), overrides)

    def _address_path(self, scope):
        key = sha256(json.dumps(scope).encode()).hexdigest()[:24]
        return self.directory / f"endpoint-{key}.json"

    def read_address(self, default, scope):
        saved = _load(self._address_path(scope)).get("url")
        try:
            return default.parse(saved) if isinstance(saved, str) and saved else default
        except ValueError:
            return default

    def save_address(self, default, scope, location):
        path = self._address_path(scope)
        if location == default:
            path.unlink(missing_ok=True)
        else:
            _save(path, {"url": location.url})

    def read_route_model(self, scope, location):
        data = _load(self._address_path(scope))
        if data.get("url") == location.url and data.get("model") in MODELS:
            return data["model"]

    def save_route_model(self, scope, location, model):
        _save(self._address_path(scope), {"url": location.url, "model": model})
