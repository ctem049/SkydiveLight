"""Read-only resident readiness and immutable per-grant overrides."""
import asyncio
from pathlib import Path
from shutil import which
from time import monotonic

from shared.actions.dialects import SHORT_JS
from shared.protocol.desktop import PLATFORMS, DesktopSupport
from shared.protocol.failures import HandshakeRejected, Rejection


DESKTOP_SUPPORT = DesktopSupport(PLATFORMS, (SHORT_JS.name,))


class Profiles:
    def __init__(self, options, policy, allowed, *, connector, ttl=5.):
        self.options, self.policy, self.allowed = options, policy, allowed
        self.support = DESKTOP_SUPPORT
        from server.runtime.policy import memory_thresholds
        memory = options["settings"].memory if options.get("background") else None
        self.thresholds = memory_thresholds(memory, policy)
        self._caps = None
        self.connector, self.ttl = connector, ttl
        self.lock = asyncio.Lock()
        self.expires, self.catalog = 0., None

    async def probe(self, cert, *, refresh=False):
        if cert not in self.allowed:
            raise PermissionError("unlisted desktop")
        return await self.health(refresh=refresh)

    async def health(self, *, refresh=True):
        """Local engine readiness for the operator, including before the first device."""
        async with self.lock:
            if refresh or monotonic() >= self.expires:
                # Never authorize from an earlier successful probe after a failed refresh.
                self.expires, self.catalog, self._caps = 0., None, None
                self.catalog, self._caps = await self._inspect()
                self.expires = monotonic() + self.ttl
            return self.catalog

    async def _inspect(self):
        from server.runtime.policy import catalog

        opts, policy = self.options, self.policy
        if "cli" in opts and not which(opts["cli"].executable):
            raise FileNotFoundError("Codex CLI unavailable")
        live = opts["settings"]
        async with self.connector(opts["foreground"]) as engine:
            check_limits(engine, live, opts.get("cli"))
            front = engine
            defaults = engine.defaults
            caps = engine.capabilities
        back = opts["background"]
        if live.memory and back and back != opts["foreground"]:
            check_roles(opts["foreground"], back)
            async with self.connector(back) as engine:
                check_limits(engine, live, opts.get("cli"))
                check_pair(opts["foreground"], back, front, engine)
        result = catalog(live, policy, self.support, scale=opts["scale"], audio=self.audio_available(),
                         thresholds=self.thresholds, caps=caps, defaults=defaults)
        return result, caps

    def speech_endpoint(self, offer):
        """Select only operator-owned endpoints, once per grant. No audio replay on failure."""
        policy = self.policy
        prefs = offer.preferences
        language = (prefs.asr_language or prefs.language) if prefs else self.options["settings"].language
        if language == "en":
            if policy.get("recognizer_en"):
                return None, policy["recognizer_en"].open
            if policy.get("asr_en_socket"):
                return policy["asr_en_socket"], None
        remote = policy.get("recognizer")
        return policy.get("asr_socket"), remote.open if remote else None

    def audio_available(self):
        if self.policy.get("recognizer") or self.policy.get("recognizer_en"):
            return True  # Configured. Live readiness requires the authorized stream handshake.
        return any(path and Path(path).is_socket() for path in
                   (self.policy.get("asr_socket"), self.policy.get("asr_en_socket")))

    def validate(self, offer):
        """Reject invalid target combinations before creating the RTC peer."""
        if offer.grant.audio and not self.audio_available():
            raise PermissionError("speech endpoint unavailable")
        options = self.resolve(offer)
        if offer.grant.audio:
            path, connect = self.speech_endpoint(offer)
            if connect is None and not (path and Path(path).is_socket()):
                raise HandshakeRejected(Rejection.AUDIO)
        from server.runtime.session import Endpoint, negotiate_actions
        endpoint = Endpoint.from_offer(offer, scale=options["scale"])
        if offer.grant.input:
            if self._caps is None or self.catalog is None or not self.catalog.defaults.stream_type:
                raise HandshakeRejected(Rejection.ACTIONS)
            try:
                negotiate_actions(offer.grant, options["settings"], endpoint, self._caps)
            except PermissionError as exc:
                raise HandshakeRejected(Rejection.ACTIONS) from exc

    def resolve(self, offer):
        if offer.preferences is None:
            return self.options
        if self.catalog is None:
            raise PermissionError("deployment not checked")
        prefs = self.catalog.check(offer.preferences)
        from server.runtime.policy import apply_preferences
        session = apply_preferences(self.options["settings"], prefs)
        return dict(self.options, settings=session, scale=prefs.scale)


def check_limits(engine, live, cli):
    context = getattr(getattr(engine, "identity", None), "runtime", {}).get("context")
    if context is not None and ((cli and cli.context_window > context)
                                or (live.memory and live.memory.limit > context)):
        raise ValueError("configured context exceeds the selected inference capacity")


def check_roles(foreground, background):
    if (foreground.model, foreground.version, foreground.digest) != (
            background.model, background.version, background.digest):
        raise ValueError("incompatible background deployment")


def check_pair(foreground, background, front, back):
    if front.capabilities != back.capabilities:
        raise ValueError("incompatible background capabilities")
    if foreground.path == background.path and front.identity.instance != back.identity.instance:
        raise ValueError("resident changed during negotiation")
    if front.defaults != back.defaults:
        raise ValueError("inconsistent sampling defaults")
    for key in ("weights_config", "snapshot"):
        a = front.identity.runtime.get(key)
        b = back.identity.runtime.get(key)
        if a and b and a != b:
            raise ValueError("background weight identity differs")
