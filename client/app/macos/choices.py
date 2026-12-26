"""Local UI selections. A saved selection never creates a session grant."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..public import VISIBLE

DIRECT = "direct-lan-v2"


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def target_key(target):
    """Don't store window titles, or substitute another window from the same app."""
    if target.kind == "window":
        from AppKit import NSRunningApplication
        surface, = target.surfaces
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(surface.pid)
        launched = app.launchDate() if app else None
        if not launched:
            return None
        return fingerprint(("window", surface.pid, launched.timeIntervalSince1970(),
                            surface.identifier, surface.name))
    from client.platform.macos.bridge import display_uuid
    ids = [s.display_id or display_uuid(s.identifier) for s in target.surfaces]
    if not all(ids):
        return None
    return fingerprint((target.kind, sorted(ids)))


def restore_preferences(catalog, saved):
    result = catalog.defaults
    values = saved.get("settings")
    if isinstance(values, dict):
        for key in catalog.editable:
            if key in values and key in VISIBLE:
                try:
                    result = catalog.check(replace(result, **{key: values[key]}))
                except (ValueError, TypeError, PermissionError, OverflowError):
                    continue
    return result


class Choices:
    def __init__(self, path=None):
        self.path = path or Path.home() / "Library/Application Support/skydivelight/choices.json"
        try:
            state = json.loads(self.path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            state = None
        self.data = {}
        if isinstance(state, dict) and isinstance(state.get("profiles"), dict):
            # Only complete preference rows belong to a profile. No device grants.
            profiles = {key: row for key, row in state["profiles"].items()
                        if isinstance(row, dict) and row.keys() == {"settings", "target"}
                        and isinstance(row["settings"], dict)}
            self.data = dict(state, profiles=profiles)

    def startup_path(self):
        value = self.data.get("path")
        if isinstance(value, str) and Path(value).is_absolute():
            path = Path(value)
            try:
                if path.is_file() and sha256(path.read_bytes()).hexdigest() == self.data.get("digest"):
                    return path
            except OSError:
                pass
        return None

    @property
    def direct(self):
        return (self.data.get("path") is None and self.data.get("digest") == DIRECT
                and isinstance(self.data.get("address"), str))

    def matches(self, path, direct):
        if direct:
            return self.direct
        return path is not None and self.startup_path() == path

    @staticmethod
    def _key(route, protocol, model, address):
        # Existing profiles refer to the original, digest-checked TOML destination.
        scope = (route, protocol, model)
        return fingerprint((*scope, address) if address else scope)

    def profile(self, route, protocol, model, *, address=None):
        key = self._key(route, protocol, model, address)
        row = self.data.get("profiles", {}).get(key)
        return row if isinstance(row, dict) else {}

    def save(self, path, digest, route, protocol, prefs=None, *, target=None,
             address=None, requested_model=None):
        if path is None and (digest != DIRECT or not address):
            raise ValueError("missing direct address")
        path = str(path) if path else None
        profiles = {}
        if self.data.get("digest") == digest and self.data.get("path") == path:
            profiles.update(self.data["profiles"])
        if prefs is not None:
            profiles[self._key(route, protocol, prefs.model, address)] = dict(
                settings={k: v for k, v in asdict(prefs).items() if k in VISIBLE}, target=target)
        data = dict(path=path, digest=digest, route=route, protocol=protocol, profiles=profiles,
                    address=address, requested_model=requested_model)
        if data == self.data:
            return
        self._store(data)

    def _store(self, data):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=self.path.parent, mode="w", delete=False)
        try:
            with tmp as f:
                json.dump(data, f)
            Path(tmp.name).replace(self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        self.data = data

    def forget(self):
        self.path.unlink(missing_ok=True)
        self.data = {}
