"""Run one explicitly granted desktop with no local GUI or device discovery."""
import asyncio
from dataclasses import dataclass, replace
from typing import Callable, Protocol

from shared.events import Grant
from shared.protocol import ClientLink
from shared.protocol.desktop import DesktopCatalog, DesktopOffer, DesktopProfile
from shared.protocol.preferences import LANGUAGES, Preferences, valid_model_id

from ..defaults import WARM_CHECK
from ..diagnostics import cleanup_step
from ..input import InputLimits, InputOptions, Rect
from ..input.contract import rect
from ..platform import DesktopBackend
from . import device
from .options import (DEFAULT_CHOICES, DEFAULT_POLICY, DevicePolicy, SessionCallbacks,
                      SessionPolicy, SessionSettings)


class PreparedChannel(Protocol):
    """Owned by this invocation. The transport pins the authenticated preflight peer."""
    pin_preflight: bool

    async def inspect(self, *, warm: bool) -> DesktopCatalog: ...
    async def connect(self, offer: DesktopOffer) -> ClientLink: ...
    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadlessSelection:
    """The local owner pins the target and model. No grant or device credentials here."""
    model: str
    profile: DesktopProfile
    monitors: tuple[Rect, ...]
    options: InputOptions
    preferences: Preferences | None = None
    language: str | None = None
    manual_priority: bool = DEFAULT_CHOICES.manual_priority
    transport: str = DEFAULT_CHOICES.transport
    warm_check: bool = WARM_CHECK

    def __post_init__(self):
        if self.language is not None and (type(self.language) is not str or self.language not in LANGUAGES):
            raise ValueError("invalid headless language")
        if (not valid_model_id(self.model) or not isinstance(self.profile, DesktopProfile)
                or not isinstance(self.options, InputOptions)
                or type(self.monitors) is not tuple or not self.monitors
                or any(type(bounds) is not tuple or rect(bounds) != bounds for bounds in self.monitors)
                or self.preferences is not None and (not isinstance(self.preferences, Preferences)
                                                      or self.preferences.model != self.model
                                                      or self.language not in (None, self.preferences.language))
                or self.transport not in ("source", "canvas") or type(self.manual_priority) is not bool
                or type(self.warm_check) is not bool):
            raise ValueError("invalid headless selection")

    def configured(self, config):
        """Reject disagreement with the owner's frozen choice before opening the route."""
        app = config["client"]
        DevicePolicy.check_selection(config, self.options, self.profile)
        language = self.preferences.language if self.preferences else self.language
        if (app.get("language", language) != language
                or app.get("manual_priority", self.manual_priority) is not self.manual_priority
                or app.get("transport", self.transport) != self.transport
                or app.get("warm_check", self.warm_check) is not self.warm_check):
            raise ValueError("configuration differs from approved headless selection")
        return SessionSettings.from_local(app)

    def plan(self, grant, settings, *, limits=None, policy=None):
        budgets = settings.resolve(limits=limits, policy=policy)
        return budgets.for_grant(grant, self.options, settings, manual_priority=self.manual_priority,
                                 transport=self.transport)


async def run_headless(grant: Grant, backend: DesktopBackend, channel: PreparedChannel | None = None, *,
                       open_channel: Callable[[], PreparedChannel] | None = None,
                       selection: HeadlessSelection, callbacks: SessionCallbacks = SessionCallbacks(),
                       settings: SessionSettings = SessionSettings(), limits: InputLimits | None = None,
                       policy: SessionPolicy | None = None):
    """The owner issues a fresh grant each time. No retry after authorization, no UI fallback."""
    failure = None
    try:
        if (channel is None) == (open_channel is None):
            raise TypeError("provide one existing channel or an opener")
        plan = selection.plan(grant, settings, limits=limits, policy=policy)
        policy = plan.policy
        if open_channel is not None:
            channel = open_channel()
        if not grant.video or channel.pin_preflight is not True:
            raise PermissionError("explicit video grant and pinned peer required")
        async with asyncio.timeout(policy.connect_timeout):
            catalog = await channel.inspect(warm=selection.warm_check)
        preferences = selection.preferences or catalog.defaults
        if selection.language is not None:
            preferences = catalog.check(replace(preferences, language=selection.language))
        device.check_model(selection.model, preferences, catalog)
        return await device.run_plan(
            grant, backend, plan, opener=channel.connect, callbacks=callbacks,
            preferences=preferences, catalog=catalog,
            confirmed_target=device.confirmed_target(selection.profile, selection.monitors))
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if channel is not None:
            with cleanup_step(failure, "preflight cleanup"):
                timeout = policy.close_timeout if isinstance(policy, SessionPolicy) else DEFAULT_POLICY.close_timeout
                async with asyncio.timeout(timeout):
                    await channel.close()
