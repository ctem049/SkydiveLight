"""Qwen rank-local image payloads. Only hashes cross the acknowledgement channel."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile


def _prefix(salt, rank):
    return f"skydivelight-{sha256(salt.encode()).hexdigest()}-{rank}-"


class References:
    """One private directory per session, on the inference host shared by its local ranks."""

    def __init__(self, salt, rank):
        self.prefix = _prefix(salt, rank)
        try:
            self.directory = tempfile.TemporaryDirectory(prefix=self.prefix)
        except OSError:
            self.directory = None

    def transport(self):
        if self.directory is None:
            return {}
        suffix = Path(self.directory.name).name.removeprefix(self.prefix)
        return {"skydivelight_features": suffix}

    def confirmed(self):
        if self.directory is None:
            return set()
        try:
            hashes = json.loads((Path(self.directory.name) / "confirmed").read_bytes())
            if isinstance(hashes, list) and all(isinstance(h, str) for h in hashes):
                return set(hashes)
        except (OSError, ValueError):
            pass
        return set()


class RankImages:
    """Bounded per process. Never evict an acknowledged item under a live caller."""

    def __init__(self, rank, limit=128):
        self.rank = rank
        self.limit = limit
        self.scopes = {}

    def hydrate(self, request, suffix):
        if not request.mm_features:
            return
        if not isinstance(suffix, str) or not re.fullmatch("[a-z0-9_]{1,32}", suffix):
            raise ValueError("invalid feature scope")
        directory = Path(tempfile.gettempdir()) / (_prefix(request.cache_salt, self.rank) + suffix)
        if directory not in self.scopes:
            self.scopes = {d: data for d, data in self.scopes.items() if d.is_dir()}
        present = directory.is_dir() and not directory.is_symlink()
        known = self.scopes.get(directory, {}) if present else {}
        free = self.limit - sum(map(len, self.scopes.values()))
        new = {}
        for index, feature in enumerate(request.mm_features):
            key = feature.mm_hash
            if feature.data is None:
                if key not in known:
                    raise ValueError("unconfirmed image reference on target rank")
                request.mm_features[index] = replace(feature, data=known[key])
            elif present and key not in known and len(new) < free:
                new[key] = feature.data
        if new:
            self.scopes.setdefault(directory, known).update(new)
        if new or (known and not (directory / "confirmed").exists()):
            try:
                with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as temp:
                    json.dump(list(known), temp)
                Path(temp.name).replace(directory / "confirmed")
            except OSError:
                # No acknowledgement means subsequent renders keep sending tensors.
                pass
