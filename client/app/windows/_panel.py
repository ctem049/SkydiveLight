"""Main-thread start window and a read-only sharing indicator."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from threading import current_thread, main_thread
from time import monotonic

from shared.protocol.preferences import model_label, valid_model_id
from client import defaults
from client.diagnostics import video_diagnostics
from client.input.contract import DEFAULT_INPUT

from ...platform.windows.capture.geometry import physical_pixels
from ...session.options import selected_microphone
from ._canvas import CanvasLayer
from .._display import Picture
from .._microphones import DeviceRefresh
from .._status import _SETUP, _end_message, ControlHints, session_summary
from .._store import _default_settings
from ..controller import SessionController
from . import _theme
from ._windows import Windows
from ..approval import Pending, StartIntent, availability
from ._settings import settings_row


_summary = partial(session_summary, hints=ControlHints(
    resume=("已暂停，按 F9 恢复", "Paused, press F9 to resume"),
    stop=("按 F10 或从任务栏的 skydivelight 停止共享", "Stop with F10 or skydivelight on the taskbar"),
    edit=("F8 取消改令　F9 确认并继续", "F8 Discard edit    F9 Confirm and resume"),
))


class Panel:
    def __init__(self, root, tk, ttk, windows, start, target, peer, microphone, language,
                 *, allow_overlay=defaults.ALLOW_OVERLAY, overlay_target=None, persistent_marks=defaults.PERSISTENT_MARKS, settings=None,
                 expected_model=None, icons=None, direct_audio=None, direct_game=DEFAULT_INPUT.game_mode):
        if settings is not None:
            language = settings.language
        self.root, self.windows = root, windows
        self.sessions = SessionController(start, settings, persistent_marks=persistent_marks)
        self.icons = icons or {}
        self.tk, self.settings = tk, settings
        self.target = overlay_target if allow_overlay else None
        self.persistent_marks = persistent_marks
        self.layer = None
        self.display_failed = False
        self._pinned_model = expected_model
        self._conflict = None
        self._resume_start = None
        self._direct_audio = direct_audio
        self._direct_device = None
        self._devices = DeviceRefresh(settings.list_devices if settings else
                                      direct_audio.read if direct_audio else None)
        if direct_audio or settings and not settings.devices:
            self._devices.request()
        self._catalog = None
        self.zh = language == "zh"
        self.microphone = microphone
        self.page = "home"
        self.last_result = None
        self.last = None
        self.ttk, self.target_name, self.peer = ttk, target, peer
        self.direct_game = tk.BooleanVar(root, direct_game) if not settings else None
        self._build()
        self.overlay = tk.Toplevel(root)
        self.overlay.withdraw()
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-topmost", True, "-alpha", 0.96)
        self.indicator = tk.Label(self.overlay, bg=_theme.LIVE, fg="white", padx="12p", pady="6p",
                                  font=("Microsoft YaHei UI", 9), wraplength="510p")
        self.indicator.pack()

    @property
    def expected_model(self):
        if self.settings and self.settings.deployments:
            return self.settings.deployments[self.settings.deployment]
        return self._pinned_model

    def _window_buttons(self, row):
        # Use the same close/stop and taskbar paths as Alt+F4 and active sharing.
        self.ttk.Button(row, text="\ue8bb", style="Close.Chrome.TButton", width=2,
                        command=self.close).pack(side="right")
        self.ttk.Button(row, text="\ue921", style="Chrome.TButton", width=2,
                        command=self.root.iconify).pack(side="right")

    def _build(self):
        root, tk, ttk = self.root, self.tk, self.ttk
        if self.settings:
            device = self.settings.microphone
            self.microphone = device.name if device else None
            self._catalog = self.settings.catalog
            self._scales = self.settings.scales, self.settings.scale_preview
        label = self.label
        root.title("skydivelight")
        # Keep both top-level wrappers layered for display affinity readback.
        root.attributes("-alpha", 0.995)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.body = ttk.Frame(root, padding=("6p", "6p"))
        self.body.pack(fill="both", expand=True)
        self.pages = {name: ttk.Frame(self.body) for name in ("home", "settings")}
        home = self.pages["home"]
        header = ttk.Frame(home)
        header.pack(fill="x")
        self.brand = ttk.Frame(header)
        self.brand.pack(side="left")
        self.app_name = ttk.Label(self.brand, text="skydivelight", style="Brand.TLabel")
        self._window_buttons(header)
        self.configure_button = ttk.Button(header, text=label("设置", "Settings"), width=-1,
                                           image=self.icons.get("settings"), compound="image", style="Settings.Chrome.TButton",
                                           command=lambda: self._navigate("settings"))
        self.configure_button.pack(side="right")
        self.start_button = ttk.Button(header, text=label(" 开始", " Start"), width=-1,
                                       image=self.icons.get("mic"), compound="left",
                                       style="Home.Start.TButton", command=self._start)
        self.start_button.pack(padx="4p", expand=True)
        self.end = ttk.Button(header, text=label("停止共享", "Stop sharing"),
                              style="Stop.TButton", command=self.stop, state="disabled")
        self.cancel = ttk.Button(header, text=label("取消", "Cancel"), command=self._cancel_start)
        self.access = ttk.Label(home, wraplength="250p", style="Sub.TLabel", justify="center")
        self.choices = []
        self.tabs = None
        self.destination = None
        self.address_entry = None
        page = self.pages["settings"]
        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(0, "4p"))
        ttk.Label(bar, text=label("设置", "Settings"), style="Title.TLabel").pack(side="left")
        self._window_buttons(bar)
        ttk.Button(bar, text=label("完成", "Done"), style="Done.TButton", width=-4,
                   command=self._done).pack(side="right")
        if self.settings:
            self._models = self.settings.models
            missing = self.settings.requested_model and self.settings.requested_model not in self._models
            if self.settings.deployments or len(self._models) > 1 or (missing and self._models):
                rows = self.settings.deployments
                if rows:
                    choices = {self._model_name(model, key): key for key, model in rows.items()}
                    current = self.settings.deployment
                else:
                    choices = {model_label(model): model for model in self._models}
                    current = self.settings.requested_model or self._models[0]
                model_row = ttk.Frame(page)
                model_row.pack(fill="x", pady=(0, "5p"))
                ttk.Label(model_row, text=label("模型", "Model")).pack(side="left", padx=(0, "15p"))
                self.destination = ttk.Combobox(model_row, values=tuple(choices), state="readonly")
                if current in choices.values():
                    self.destination.current(tuple(choices.values()).index(current))
                self.destination.pack(fill="x", expand=True)
                self.destination.bind("<<ComboboxSelected>>", lambda event: self._change(
                    "deployment" if rows else "model", choices[event.widget.get()]))
            if self.settings.addresses:
                self._address_row(page)
            self.tabs, self.choices = settings_row(page, tk, ttk, self.settings, label, self._change)
        else:
            control = ttk.Checkbutton(page, text=label("游戏模式", "Game mode"), variable=self.direct_game,
                                      style="Switch.TCheckbutton")
            control.pack(anchor="w")
        ttk.Label(page, style="Detail.TLabel", wraplength="250p", text=label(
            "点击开始后共享所选画面和可用的麦克风，并允许键鼠控制。F8 暂停键鼠，F9 恢复，F10 停止共享。Ctrl+Alt+F8 切换麦克风。",
            "Start shares the selected screen and available mic and allows input. "
            "F8 pauses input, F9 resumes, F10 stops sharing. Ctrl+Alt+F8 toggles the mic."
        )).pack(anchor="w", pady="6p")
        self.footer = ttk.Frame(self.body)
        self.footer.pack(side="bottom", fill="x")
        # A common parent lets one status block move between the compact header and the full footer.
        self.status = status = ttk.Frame(self.body)
        self.identity = ttk.Label(status, wraplength="250p", style="Model.TLabel", justify="center")
        self.message = ttk.Label(status, text=label("尚未共享", "Not sharing"), wraplength="250p",
                                 style="Sub.TLabel", justify="center")
        self.message.pack(pady=(3, 0))
        self.history = ttk.Label(self.footer, wraplength="250p", style="Sub.TLabel", justify="center")
        self.pages[self.page].pack(fill="both", expand=True)
        self._availability()

    def _address_row(self, page):
        ttk, label = self.ttk, self.label
        row = ttk.Frame(page)
        row.pack(fill="x", pady=(0, "6p"))
        bar = ttk.Frame(row)
        bar.pack(fill="x")
        ttk.Label(bar, text=label("服务器地址", "Server address")).pack(side="left")
        ttk.Button(bar, text=label("保存并连接", "Save and connect"), width=-1,
                   style="Done.TButton", command=self._apply_address).pack(side="right")
        ttk.Button(bar, text=label("恢复默认", "Reset"), width=-1, style="Link.TButton",
                   command=lambda: self._apply_address(reset=True)).pack(side="right")
        self._editing = self.settings.endpoint
        self.address_entry = ttk.Entry(row, width=42, font=("Segoe UI", 10))
        self.address_entry.insert(0, self._editing[1].authority)
        self.address_entry.pack(fill="x")
        self.address_entry.bind("<Return>", lambda event: self._apply_address())
        self.address_error = ttk.Label(row, foreground="#952e1f", style="Sub.TLabel", wraplength="288p")

    def _apply_address(self, *, reset=False):
        if (self.view is not None or self.closing or self._intent or self.page != "settings"
                or self._editing != self.settings.endpoint):
            return False
        try:
            self.settings.set_address(None if reset else self.address_entry.get())
        except ValueError:
            error = self.label("请填写主机名或 IP 和端口，例如 desktop.example.org:7443",
                               "Enter a host or IP and port, e.g. desktop.example.org:7443")
        except OSError:
            error = self.label("无法保存地址，请检查设置目录。", "Could not write to the settings folder.")
        else:
            self._editing = None
            self._reload()
            return True
        self.address_error.configure(text=error)
        self.address_error.pack(anchor="w")
        self.address_entry.focus_set()
        return False

    def _done(self):
        if self.address_entry and self.address_entry.get() != self._editing[1].authority:
            if not self._apply_address():
                return
        self._navigate("home")

    def _available_features(self):
        flags = {"input": True, "audio": bool(self.microphone), "overlay": self.target is not None}
        if self.settings:
            for key in flags:
                flags[key] = flags[key] and not self.settings.unavailable(**{key: True})
        return flags

    def _can_record_overlay(self, layout):
        from ...platform.windows.capture import Window
        return self.target is not None and not isinstance(self.target, Window) and bool(layout) and len(layout) == 1

    def _preview_access(self, available):
        target = self.target_name
        peer = self.peer
        if self.settings:
            if self.settings.target_labels:
                target = self.label(*self.settings.target_labels)
            if self.settings.addresses:
                peer = self.settings.endpoint[1].url
        names = []
        if self.view:
            grant = self.view.grant
            active = grant.input, grant.audio, grant.overlay
        else:
            active = available["input"], available["audio"], available["overlay"]
        if active[0]:
            names.append(self.label("键鼠", "Input"))
        if active[1]:
            names.append(self.label("麦克风", "Mic") + " · " + self.microphone)
        if active[2]:
            names.append(self.label("字幕与批注", "Captions and marks"))
            if (self.settings and self.settings.local.record_overlay
                    and self._can_record_overlay(self.settings.checked_layout)):
                names.append(self.label("录屏可见字幕与批注", "Captions and marks visible to recorders"))
        text = f"{target} → {peer}"
        if names:
            text += "\n" + " / ".join(names)
        self.access.configure(text=text)
        self.access.pack(pady=("4p", 0))

    def _cancel_start(self):
        if self.view is not None or self.closing:
            return
        self.sessions.cancel()
        self._resume_start = None
        self._devices.cancel()
        self._availability()

    def _start(self):
        if (self.page != "home" or self.view is not None or self.closing or self._intent
                or self._resume_start or self._devices.pending
                or not availability(self.settings, self.expected_model).start):
            return
        request = self._selection()
        if request.audio:
            self._devices.request()
            if self._devices.pending:
                self._resume_start = request
                self._availability()
                return
        self.authorize()

    def _navigate(self, page):
        if self.view is not None or self.closing:
            return
        self.sessions.cancel()
        self._resume_start = None
        if page == "settings":
            self._devices.request()
            if self.settings and self.settings.catalog != self._catalog:
                self._reload()
        self.pages[self.page].pack_forget()
        self.page = page
        self.pages[page].pack(fill="both", expand=True)
        self.root.geometry("")
        self._availability()

    @staticmethod
    def _model_name(model, key):
        name = model_label(model)
        return name if not key or name.casefold() == key.casefold() else f"{name} · {key}"

    def _identity(self, state):
        model = self._catalog.defaults.model if self._catalog else None
        address = self.settings.deployment if self.settings else None
        text = ""
        ready = False
        if model:
            prefix = (self.label("服务模型　", "Server model   ") if self.settings.catalog else
                      self.label("上次核对的模型　", "Last known model   "))
            name = self._model_name(model, address)
            ready = self.page == "home" and state.start and not self._conflict
            text = name + self.label(" 已就绪", " is ready") if ready else prefix + name
        elif self.expected_model:
            text = self.label("待核对模型　", "Requested model   ") + self._model_name(self.expected_model, address)
        if self._conflict and self._conflict != (model or self.expected_model):
            name = model_label(self._conflict)
            text += self.label(f"　没有切换到 {name}。请先退出当前实例。",
                               f"   Did not switch to {name}. Exit this instance first.")
        # Never squeeze errors, sharing details or long deployment names into the launch row.
        compact = (ready and not self.view and len(text) <= 20 and not self.settings.scale_changed and not self.settings.unsaved
                   and self.microphone is not None and self.settings.catalog.audio)
        if compact:
            self.app_name.pack_forget()
        else:
            self.app_name.pack(side="left", padx=("2p", 0))
        self.status.pack(in_=self.brand if compact else self.footer, side="left" if compact else "top",
                         padx=("2p", 0) if compact else 0)
        self.message.pack(anchor="w" if compact else "center", pady=(0 if compact else 3, 0))
        if text and not (self.page == "settings" and self.destination and model and
                         self.settings.catalog and not self._conflict and not state.mismatch):
            self.identity.pack(before=self.message, anchor="w" if compact else "center",
                               pady=(0 if self.page == "home" else "4p", 0))
        else:
            self.identity.pack_forget()
        self.identity.configure(text=name if compact else text, compound="right",
                                image=self.icons.get("dot", "") if ready else "",
                                style="Ready.TLabel" if compact else "Model.TLabel")
        if self.last_result and self.page == "home":
            self.history.pack(pady=(3, 0))
        else:
            self.history.pack_forget()
        self.history.configure(text=(self.label("上次会话　", "Last session   ") + self.last_result
                                     if self.last_result else ""))
        # Tk keeps the last requested height when its final child moves elsewhere.
        if self.footer.pack_slaves():
            self.footer.pack(side="bottom", fill="x")
        else:
            self.footer.pack_forget()

    def _availability(self):
        pending = self._intent is not None or self._resume_start is not None
        state = availability(self.settings, self.expected_model, pending=pending)
        self._identity(state)
        available = self._available_features()
        self._preview_access(available)
        enabled = state.start and not self._devices.pending
        if pending:
            self.start_button.pack_forget()
            self.cancel.pack(padx="4p", expand=True)
        else:
            self.cancel.pack_forget()
            self.start_button.pack(padx="4p", expand=True)
        self.start_button.configure(state="normal" if enabled else "disabled")
        configurable = not pending
        self.configure_button.configure(state="normal" if configurable else "disabled")
        if not self.settings:
            if self._devices.pending:
                text = self.label("正在检查麦克风…", "Checking microphones…")
            elif self._direct_audio and not self.microphone:
                text = self.label("麦克风不可用，仍可共享画面。", "Microphone unavailable. Screen sharing is available.")
            else:
                text = self.label("尚未共享", "Not sharing")
            self.message.configure(text=text)
            return
        catalog = self.settings.catalog
        self._shown_catalog = catalog
        editable = state.editable
        if self.destination:
            self.destination.configure(state="readonly" if self._intent is None else "disabled")
        for control in self.choices:
            active = "normal" if control.winfo_class() == "TCheckbutton" else "readonly"
            control.configure(state=active if configurable and (editable or not self._catalog) else "disabled")
        if self._intent is not None:
            self.message.configure(text=self.label("正在复核连接", "Checking connection."))
        elif state.mismatch:
            name = model_label(self.expected_model)
            self.message.configure(text=self.label(f"当前服务与所选 {name} 不符，请检查连接。",
                                                   f"Server does not match {name}. Check the connection."))
        elif not catalog:
            if self.settings.failure in _SETUP:
                text = self.label(*_SETUP[self.settings.failure])
            elif self.settings.failure == "TargetUnavailable":
                text = self.label("共享目标或画面比例不可用", "Target or image scale unavailable")
            elif self.settings.failure == "FileNotFoundError":
                text = self.label("请检查本机配置和身份文件。", "Check local configuration and identity files.")
            elif self.settings.failure == "ServerIdentityUnavailable":
                text = self.label("未收到服务身份，请检查端口和两端接入模式。",
                                  "No server identity. Check the port and access mode on both ends.")
            elif self.settings.failure == "SSLCertVerificationError":
                text = self.label("服务身份验证失败，请与管理员核对地址和证书。",
                                  "Verify the server address and certificate with the administrator.")
            elif self.settings.failed:
                text = self.label("连接或视频预检失败，正在重试", "Connection or video check failed. Retrying.")
            else:
                text = self.label("正在检查连接", "Checking connection")
            self.message.configure(text=text)
        elif state.incompatible == "platform":
            self.message.configure(text=self.label("当前模型服务不支持此平台。", "This platform is unavailable."))
        elif state.incompatible == "protocol":
            self.message.configure(text=self.label("当前服务不支持 JavaScript (short_js)。", "JavaScript (short_js) is unavailable on this server."))
        elif self.settings.scale_changed:
            self.message.configure(text=self.label("上次的画面比例不适用，请确认当前选择。",
                                                   "Previous scale unavailable. Check the new selection."))
        elif self.settings.unsaved:
            self.message.configure(text=self.label("设置仅本次生效", "Settings apply for this session only"))
        elif self._devices.pending:
            self.message.configure(text=self.label("正在检查麦克风…", "Checking microphones…"))
        elif not self.microphone or not catalog.audio:
            self.message.configure(text=self.label("语音暂不可用", "Speech unavailable."))
        elif self.page == "settings" and self.address_entry:
            self.message.configure(text=self.label("已连接 · 尚未共享", "Connected · Not sharing"))
        else:
            self.message.configure(text=self.label("尚未共享", "Not sharing"))

    def _reload(self):
        # Rebuild widgets without changing the in-memory feature choices.
        tab = self.tabs.index("current") if self.tabs and self.page == "settings" else None
        draft = (self.address_entry.get() if self.address_entry and self.page == "settings"
                 and self._editing == self.settings.endpoint else None)
        if self.settings:
            self.zh = self.settings.language == "zh"
        self.body.destroy()
        self._build()
        if draft is not None and self.address_entry:
            self.address_entry.delete(0, "end")
            self.address_entry.insert(0, draft)
        if self.tabs and tab is not None:
            self.tabs.select(tab)

    def _change(self, key, value):
        if self.view is not None or self.closing or self._intent or self._resume_start:
            return
        if key == "model":
            if self.page == "settings" and value in self.settings.models:
                self.settings.choose_model(value)
                self._reload()
            return
        if key == "deployment":
            if self.page == "settings" and value != self.settings.deployment:
                self.settings.switch(value)
                self._reload()
            return
        self.settings.save(**{key: value})
        if key in ("language", "microphone"):
            self._reload()
        else:
            self._availability()

    def label(self, cn, en):
        return cn if self.zh else en

    @property
    def view(self):
        return self.sessions.active

    @property
    def closing(self):
        return self.sessions.closed

    @property
    def start(self):
        return self.sessions.start

    @property
    def _intent(self):
        return self.sessions.pending

    def _selection(self):
        available = self._available_features()
        return StartIntent.capture(
            self.settings, **available,
            microphone=bool(self.microphone), display=self.target is not None)

    def authorize(self, *, checked=None):
        if self.page != "home" or self.view is not None or self.closing or self._devices.pending:
            return
        try:
            result = self.sessions.authorize(
                self._selection(), self.expected_model, checked=checked,
                prepare=self._prepare_share, attach=self._attach_layer, show=self._show_share)
        except Exception:
            self.finish(self.label("启动失败，请检查窗口采集排除与本机环境。",
                                   "Start failed. Check window capture exclusion and local setup."))
            return
        if isinstance(result, Pending):
            self._availability()

    def _prepare_share(self, view):
        if self.direct_game is not None:
            view.direct_game_mode = self.direct_game.get()
        self.started = monotonic()
        self.last = None
        self.display_failed = False
        self.start_button.pack_forget()
        self.cancel.pack_forget()
        self.configure_button.configure(state="disabled")
        self._identity(availability(self.settings, self.expected_model))
        self._preview_access(self._available_features())
        self.end.pack(side="right")
        self.end.configure(state="normal")
        self.render()
        self.overlay.deiconify()
        self.overlay.update_idletasks()
        self.windows.exclude(self.root)
        self.windows.exclude(self.overlay, passive=True)

    def _attach_layer(self, view):
        self.layer = CanvasLayer(self.tk, self.root, self.windows, self.target, zh=self.zh,
                                 cross_screen=bool(view.selection and view.selection.local.cross_screen_marks))
        if (view.selection and view.selection.local.record_overlay
                and self._can_record_overlay(view.selection.layout)):
            view.selection = replace(view.selection, overlay_handle=self.layer.hwnd)
        self.overlay.lift()

    def _show_share(self, _view, downgraded):
        if downgraded:
            self._close_layer()
            self.display_failed = True
            self._preview_access(self._available_features())
            self.render()
        self.root.iconify()  # Keep the ordinary Stop button accessible from the taskbar.

    def render(self):
        state = self.view.snapshot()
        if state.done:
            self.finish(_end_message(state, self.label))
            return
        if self.layer:
            try:
                picture = self.layer.read(self.view.display) if state.video == "live" else Picture()
                self.view.annotations(self.layer.render(picture))
            except Exception:
                # Isolate optional drawing errors. The privacy indicator stays active.
                self.display_failed = True
                self.view.display.clear(close=True)
                self._close_layer()
                self.view.annotations(())
        current = _summary(self.zh, self.view.grant, state, monotonic() - self.started)
        if (self.layer and state.video == "live" and self.view.selection
                and self.view.selection.overlay_handle):
            if self.windows.recordable(self.layer.hwnd):
                current = (*current, self.label("录屏和共享可见字幕与批注", "Captions and marks visible to recorders"))
            else:
                current = (*current, self.label("当前采集无法分离，录屏已隐藏字幕与批注",
                                                "Capture isolation unavailable. Overlay hidden from recorders."))
        if self.display_failed:
            current = (*current, self.label("字幕与批注已关闭，请检查共享目标。",
                                            "Drawing stopped. Check the shared target."))
        if current == self.last:
            return
        self.last = current
        self.message.configure(text="\n".join(current))
        color = _theme.PAUSED if state.paused or state.stopping else _theme.LIVE
        self.indicator.configure(text="\n".join(current), bg=color)
        self.overlay.update_idletasks()
        x = max(0, (self.overlay.winfo_screenwidth() - self.overlay.winfo_reqwidth()) // 2)
        self.overlay.geometry(f"+{x}+12")

    def stop(self):
        if self.view is not None:
            self.view.stop()
            self.end.configure(state="disabled")

    def _close_layer(self):
        layer, self.layer = self.layer, None
        if layer:
            try:
                layer.close()
            except Exception:
                self.display_failed = True

    def finish(self, message):
        self.last_result = message
        self._close_layer()
        self.sessions.retire(self.view)
        self.end.pack_forget()
        self._navigate("home")
        self.overlay.withdraw()
        if not self.closing:
            self.root.deiconify()
        self.end.configure(state="disabled")
        self.message.configure(text=message)
        if self.settings and not self.closing:
            self.settings.refresh()
            self._availability()

    def close(self):
        self._resume_start = None
        self._devices.cancel()
        self.sessions.close()
        if self.view:
            self.end.configure(state="disabled")

    def _checked(self):
        """A background result alone never creates authorization."""
        intent = self._intent
        catalog = self.settings.catalog
        if not catalog:
            self.sessions.cancel()
            self._resume_start = None
        if self._models != self.settings.models:
            self._reload()
        elif not catalog and self._catalog and self.page == "settings":
            self._reload()
        elif catalog and (catalog != self._catalog or
                          (self.settings.scales, self.settings.scale_preview) != self._scales):
            self._reload()
        elif intent or not catalog or catalog != self._shown_catalog:
            # Do not reconfigure a posted combobox on an unchanged idle probe.
            self._availability()
        if intent and catalog:
            self.authorize(checked=intent)

    def _devices_ready(self, devices):
        resume, self._resume_start = self._resume_start, None
        if self._direct_audio:
            self.microphone, self.sessions.start = self._direct_audio.bind(devices)
            device = selected_microphone(devices, self._direct_audio.key)
            if device != self._direct_device:
                self._direct_device = device
                resume = None
            self._reload()
        elif self.settings.apply_devices(devices):
            self._reload()
        else:
            self._availability()
        if resume and self.page == "home" and resume == self._selection():
            self.authorize()

    def tick(self):
        try:
            wake = self.windows.wake_requested()
            if wake and not self.closing:
                if valid_model_id(wake):
                    self._conflict = wake
                self._identity(availability(self.settings, self.expected_model))
                self.root.deiconify()
                self.root.lift()
            if self.view is not None:
                self.render()
            elif not self.closing:
                if self.settings and self.settings.poll():
                    self._checked()
                devices = self._devices.poll()
                if devices is not None:
                    self._devices_ready(devices)
            if self.closing and self.view is None:
                self.root.quit()
            else:
                self.root.after(50, self.tick)
        except Exception:
            # Do not silently leave a grant running after losing the privacy UI.
            self.root.quit()
            raise


def run(start, target, peer, microphone, language, *, allow_overlay=None,
        overlay_target=None, persistent_marks=defaults.PERSISTENT_MARKS, settings=None, expected_model=None, direct_audio=None, direct_game=DEFAULT_INPUT.game_mode):
    if current_thread() is not main_thread():
        raise RuntimeError("run_panel requires the main thread")
    if allow_overlay is None:
        allow_overlay = defaults.ALLOW_OVERLAY and overlay_target is not None
    names = (target, peer) if microphone is None else (target, peer, microphone)
    if (not callable(start) or language not in ("zh", "en")
            or type(allow_overlay) is not bool or type(persistent_marks) is not bool
            or allow_overlay and overlay_target is None
            or expected_model is not None and not valid_model_id(expected_model)
            or any(not isinstance(s, str) or not s.strip() for s in names)):
        raise ValueError("expected a local start callback and explicit display names")
    if sys.platform != "win32":
        raise OSError("The sharing panel requires Windows")
    pixels = physical_pixels() if allow_overlay and overlay_target is not None else nullcontext()
    with Windows(expected_model) as windows, pixels, video_diagnostics(_default_settings().parent / "logs"):
        if windows is None:
            return
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
        root.withdraw()
        panel = None
        try:
            panel = Panel(root, tk, ttk, windows, start, target, peer, microphone, language,
                          allow_overlay=allow_overlay, overlay_target=overlay_target,
                          persistent_marks=persistent_marks, settings=settings,
                          expected_model=expected_model, icons=_theme.install(root, tk, ttk),
                          direct_audio=direct_audio, direct_game=direct_game)
            windows.custom_frame(root)
            root.deiconify()
            root.after(50, panel.tick)
            root.mainloop()
        finally:
            try:
                if panel:
                    panel.sessions.close()
            finally:
                root.destroy()
