"""Load file-relative paths and server identity stores, without importing any launcher."""
from hashlib import sha256
from pathlib import Path
import tomllib


def _trusted_paths(config, path):
    """Resolve the optional built-in TLS store for each deployment."""
    network = config.get("network")
    manual = {"ca", "certificate", "key"}
    if network is None or manual.intersection(network) or "client_certificates" in config.get("server", {}):
        return {}
    server = "server" in config
    if server == ("client" in config):
        return {}
    stores = {}
    for name, section in config.get("deployments", {None: network}).items():
        if manual.intersection(section):
            continue
        suffix = "" if name is None else "-" + sha256(name.encode()).hexdigest()[:16]
        stores[name] = path.parent / "certs" / (path.name + suffix + ".lan")
    return stores


def _check_desktop(config):
    """Validate file keys before internal defaults or provider objects are added."""
    from shared.protocol.preferences import DESKTOP_EDITS

    roles = {"client", "server"} & config.keys()
    if not roles:
        return
    if len(roles) != 1:
        raise ValueError("choose either [client] or [server]")
    role, = roles
    section = config[role]
    common = {"network", "access", "rtc", role}
    if role == "server":
        tables = {"models", "foreground", "background", "cli", "sampling", "observation",
                  "speech", "asr", "asr_en", "memory"}
        keys = {"model", "language", "scale", "interpolation", "video_timeout", "recent_results",
                "continuous_task", "early_voice", "show_progress", "editable",
                "max_thinking", "suggested_thinking", "compaction_thresholds",
                "allow_input", "allow_overlay", "client_certificates"}
        editable = section.get("editable", [])
        if (not isinstance(editable, list) or any(not isinstance(k, str) for k in editable)
                or len(set(editable)) != len(editable) or set(editable) - DESKTOP_EDITS):
            raise ValueError("[server].editable accepts unique choices from " + ", ".join(sorted(DESKTOP_EDITS)))
    else:
        tables = {"encoder", "input", "deployments"}
        from client.input.contract import DEFAULT_INPUT
        platform = section.get("platform", DEFAULT_INPUT.platform)
        keys = {"platform", "language", "deployment", "expected_model", "target",
                "manual_priority", "warm_check", "preflight", "transport",
                "frame_age_s", "action_lifetime_s", "audio_max_age_ms", "video_retries"}
        if platform in ("windows", "macos"):
            keys.update(("persistent_marks", "allow_overlay"))
        if platform == "windows":
            keys.update(("monitor", "hwnd", "capture_library", "microphone", "preferences_path",
                         "peer_label", "mapping", "cross_screen_marks", "record_overlay"))
        elif platform == "macos":
            keys.add("show_cursor")
        inputs = config.get("input", {})
        if not isinstance(inputs, dict) or "platform" in inputs:
            raise ValueError("use [client].platform to select the device backend")
    if extra := config.keys() - common - tables:
        raise ValueError(f"unknown {role} sections: {sorted(extra)}")
    if extra := section.keys() - keys:
        raise ValueError(f"unknown [{role}] settings: {sorted(extra)}")


def read_config(path: Path):
    """Resolve portable, file-relative paths without changing the process cwd."""
    with path.open("rb") as src:
        config = tomllib.load(src)
    if {"_stores", "_trusted"} & config.keys():
        raise ValueError("reserved configuration key")
    tables = ("models", "deployments", "network", "client", "server", "rtc", "cli", "asr", "asr_en",
              "engine", "model", "service", "observation", "sampling", "foreground", "memory", "access")

    def validate_tables(settings):
        for key in tables:
            if key in settings and not isinstance(settings[key], dict):
                raise ValueError(f"expected a table for {key}")

    validate_tables(config)
    if not isinstance(config.get("engine", {}).get("tuning", {}), dict):
        raise ValueError("expected an [engine.tuning] table")
    _check_desktop(config)
    if any(not isinstance(route, dict) for route in config.get("deployments", {}).values()):
        raise ValueError("expected a table for each deployment")
    entries = [(k, v) for k, v in config.items() if k != "deployments"]
    for variant in config.get("models", {}).values():
        if not isinstance(variant, dict) or variant.keys() - {
                "foreground", "background", "sampling", "observation", "memory", "cli"}:
            raise ValueError("invalid gateway model configuration")
        validate_tables(variant)
        entries.extend(variant.items())
    entries.extend(config.get("deployments", {}).items())
    for _, section in entries:
        if not isinstance(section, dict):
            continue
        for key in ("ca", "certificate", "key", "library", "capture_library", "preferences_path",
                    "weights", "profile", "socket", "upstream"):
            if key in section:
                if not isinstance(section[key], str) or not section[key].strip():
                    raise ValueError(f"invalid path for {key}")
                section[key] = str(path.parent / section[key])
        if "client_certificates" in section:
            if not isinstance(section["client_certificates"], list):
                raise ValueError("expected a list of allowed certificate files")
            section["client_certificates"] = [
                str(path.parent / p) for p in section["client_certificates"]]
    for source in (config, *config.get("models", {}).values()):
        cli = source.get("cli", {})
        if "catalog" in cli:
            cli["catalog"] = path.parent / cli["catalog"]
        if any(separator in cli.get("executable", "") for separator in ("/", "\\")):
            cli["executable"] = str(path.parent / cli["executable"])
    return config


def _has_identity(folder):
    """Inspect only the matching store. Do not read keys or ignore access errors."""
    try:
        return any(entry.suffix in {".pem", ".key"} for entry in folder.iterdir())
    except FileNotFoundError:
        return False


def desktop_mode(config, path):
    """Honor configured TLS and the active identity of this desktop profile."""
    from transport.endpoints import tls_url

    access = config.get("access", {})
    if not isinstance(access, dict) or access.keys() - {"mode"}:
        raise ValueError("expected [access].mode")
    mode = access.get("mode")
    if "mode" in access and mode not in ("external", "trusted", "manual"):
        raise ValueError("access.mode must be external, trusted or manual")
    stores = _trusted_paths(config, path)
    if not stores or len(stores) != len(config.get("deployments", {None: None})):
        if mode in ("external", "trusted"):
            raise ValueError("explicit certificates require manual TLS")
        return "manual"
    sections = [config["network"], *config.get("deployments", {}).values()]
    tls = any("server_name" in s or tls_url(s.get("url"))
              for s in sections)
    if mode:
        if mode == "external" and tls:
            raise ValueError("external desktop transport cannot use TLS settings")
        return mode
    if tls or any(_has_identity(folder) for folder in stores.values()):
        return "trusted"
    return "external"


def configure_access(config, path):
    mode = desktop_mode(config, path)
    config.setdefault("access", {})["mode"] = mode
    if mode == "trusted":
        config["_trusted"] = _trusted_paths(config, path)


def load(path, *, desktop=True):
    """Apply the desktop trust store only after resolving the source configuration."""
    path = Path(path).resolve()
    config = read_config(path)
    if "server" in config and "foreground" in config:
        from .compaction import configure
        cli = config.get("cli", {})
        for route in (config, *config.get("models", {}).values()):
            if "foreground" in route:
                configure(route, route.get("cli", cli).get("context_window", 1 << 20))
    if desktop and "network" in config:
        configure_access(config, path)
    return config
