"""Bind an AppKit picker selection to a single shared authorization and session view."""
from dataclasses import replace

from client.app import SessionView
from client.app._display import Picture
from client.app.approval import StartIntent
from client.app.controller import SessionController
from client.app.preferences import ProfileSettings
from client.application import LocalAdmission
from client.input.contract import Refused, points_allowed
from client.input.reasons import localized
from client.platform.macos.bridge import raise_window
from client.platform.macos.geometry import FrameMaps, unique_window, windows
from client.platform.macos.session import CAPABILITIES
from client.platform.target import TargetIdentity


def project_picture(mapping, picture):
    """Project only known frame references, clipped to one authorized surface each."""
    surfaces = mapping.target.surfaces
    marks = [[] for _ in surfaces]
    for mark in picture.marks:
        try:
            points = mark.project(mapping.binding(mark.frame))
        except (Refused, ValueError):
            continue
        for i, surface in enumerate(surfaces):
            if points_allowed((surface.bounds,), points):
                x, y, right, bottom = surface.bounds
                local = tuple((u-x, v-y) for u, v in points)
                marks[i].append(replace(mark, points=local, size=(right-x, bottom-y)))
                break
    if not mapping.scope():
        return tuple(Picture() for _ in surfaces)
    return tuple(Picture(picture.captions if i == 0 else (), tuple(items), picture.pin_full)
                 for i, items in enumerate(marks))


def focus_selected_window(target):
    selected, = target.surfaces
    if unique_window(windows(), selected.pid, selected.bounds) == selected:
        return raise_window(selected)
    return False


_VIDEO_ERRORS = {
    "PermissionError": ("请检查屏幕录制权限及共享授权", "Check Screen Recording and sharing permissions."),
    "TargetChanged": ("共享目标已变化，请刷新并重新选择", "Target changed. Refresh and select it again."),
    "StreamStartError": ("系统无法启动屏幕采集，请检查屏幕录制权限", "Capture failed to start. Check Screen Recording."),
    "StreamStoppedError": ("系统已中断屏幕采集，请检查显示器或锁屏状态", "Capture interrupted. Check the display or unlock the screen."),
    "FrameSizeError": ("采集画面尺寸已变化，请刷新并重新选择", "Frame size changed. Refresh and select the target again."),
    "TimeoutError": ("超时未收到新画面，请检查共享目标", "No new frames. Check the sharing target."),
    "TransientEncodeError": ("视频编码失败，请降低分辨率后重试", "Encoding failed. Lower the resolution and try again."),
    "OSError": ("无法读取屏幕画面，请重新启动会话", "Cannot read screen frames. Restart the session."),
}


def _chinese(zh, en):
    return zh


class MacSessionView(SessionView):
    _video_message = ("", "")
    waiting_for_frame = True

    @property
    def video_detail(self):
        return self.video_message(_chinese)

    def video_message(self, label):
        return label(*self._video_message)

    def input_detail(self, snapshot, label=_chinese):
        if snapshot.issue_until <= self._clock():
            return ""
        status = {"cancelled": ("动作已取消", "Action cancelled"), "partial": ("动作部分完成", "Action partly completed"),
                  "failed": ("动作执行失败", "Action failed"), "not_sent": ("动作未发送", "Action not sent"),
                  "unknown": ("动作结果未知", "Action result unknown")}.get(snapshot.input_issue)
        if not status:
            return ""
        message = label(*status)
        if snapshot.input_reason:
            message += " · " + localized(snapshot.input_reason, label)
        return message

    def update(self, **changes):
        # Keep only known diagnostics and select the language when the panel renders.
        if changes.get("video") is not None:
            self._video_message = _VIDEO_ERRORS.get(
                changes["video"], ("请停止会话并重新选择共享目标", "Stop the session and select the sharing target again."))
        super().update(**changes)

    def should_hide_panel(self, snapshot):
        if not self.waiting_for_frame or snapshot.stopping or snapshot.done:
            return False
        if snapshot.video in ("sent", "live"):
            self.waiting_for_frame = False
            return True
        return False


class LocalControl:
    def __init__(self, view):
        self.view = view
        self.callback = None
        self.mask = 0

    def registered(self, mask):
        self.mask = mask

    def bind(self, callback):
        self.view.bind(callback)
        self.callback = callback

    def send(self, kind):
        if self.callback and not self.view.snapshot().stopping:
            self.callback(kind)


class MacController(SessionController):
    """AppKit selects the route and target in the same panel, before each grant."""

    def __init__(self, loop, directory):
        super().__init__(self._start, view_factory=MacSessionView)
        self.loop, self.directory = loop, directory

    @staticmethod
    async def _start(grant, view):
        selected = view.selection
        return await view.manager.start(
            grant, view, target=view.mapping.target, mapping=view.mapping, route=selected.endpoint[0],
            protocol=selected.local.action_protocol, preferences=selected.selected,
            microphone=selected.microphone, control=view.control, paste=selected.local.type_paste)

    def begin(self, manager, catalog, *, target, route, protocol, preferences, microphone,
              input, overlay, paste, attach, show, location=None, model=None):
        if self.active is not None or self.closed:
            raise RuntimeError("session still active")
        if (paste and not (input and manager.local.type_paste)
                or overlay and not manager.app["allow_overlay"]
                or manager.target is not None and manager.target != target.kind):
            raise PermissionError("selection outside the configured scope")
        self.persistent_marks = manager.app["persistent_marks"]
        mapping = FrameMaps(target)
        admission = LocalAdmission(CAPABILITIES, manager.policy, TargetIdentity(mapping.scope),
                                   target.kind, self.persistent_marks)
        local = replace(manager.local, action_protocol=protocol, type_paste=paste)
        models = {key: value.model for key, value in manager.routes.items() if key is not None}
        # Readiness has already completed. The session checks again on its pinned
        # connection, after binding Stop and before any grant bytes are sent.
        settings = self.settings = ProfileSettings(
            None, self.directory, preferences.language, platform="macos", loop=self.loop,
            deployments=models, deployment=route, local=local, microphone=microphone,
            layout=lambda: mapping.layout, desktop=target.kind == "desktop", admission=admission)
        settings.locations[route] = location
        settings.requested_model = model
        settings.load(catalog)
        settings.local = local
        settings.selected = catalog.check(preferences)
        intent = StartIntent.capture(
            settings, input=input, audio=microphone is not None, overlay=overlay,
            microphone=microphone is not None, display=manager.app["allow_overlay"])

        def present(view, downgraded):
            view.manager, view.mapping, view.control = manager, mapping, LocalControl(view)
            show(view, downgraded)

        return self.authorize(intent, manager.routes[route].model, prepare=lambda _: target.validate(),
                              show=present, attach=lambda _: attach(mapping))
