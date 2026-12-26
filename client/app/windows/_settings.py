"""Local settings work offline. Model controls appear only after discovery."""
from shared.protocol.geometry import MODEL

from ..preferences import speech_choices, threshold_choices


def settings_row(parent, tk, ttk, settings, label, on_change):
    """Group settings by purpose. Keep locked values visible but inactive."""
    catalog, current = settings.catalog, settings.selected
    # None means a two-state switch. Keep field definitions and display order together.
    general = [
        ("language", label("语言", "Language"), {"English": "en", "简体中文": "zh"}),
    ]
    if catalog and "asr_language" in catalog.editable:
        general.append(("asr_language", label("语音识别语言", "Speech recognition"), speech_choices(label)))
    if settings.devices:
        general.append(("microphone", label("麦克风", "Microphone"),
                        {f"{i + 1}. {m.name}": m for i, m in enumerate(settings.devices)}))
    general.append(("game_mode", label("游戏模式（全桌面 FPS 相对移动）", "Game mode (FPS on full desktop)"), None))
    observation = []
    if catalog:
        thinking = catalog.thinking_choices(current)
        budgets = {str(v): v for v in thinking}
        names = {"auto": label("自动", "Auto") + settings.scale_preview,
                 "fixed": label("固定画布", "Fixed canvas") + f" · {MODEL[0]}×{MODEL[1]}"}
        scales = {names.get(v, v): v for v in settings.scales}
        observation = [
            ("scale", label("画面比例", "Image scale"), scales),
        ]
        observation.append(("thinking", label("思考预算", "Thinking budget"), budgets))
        if catalog.thresholds:
            observation.append(("compaction", label("压缩阈值", "Compaction threshold"),
                                threshold_choices(catalog, label)))

    controls = []
    pages = ttk.Notebook(parent)
    pages.pack(fill="x")
    for group, fields in ((label("通用", "General"), general),
                          (label("观察与推理", "Observation"), observation)):
        frame = ttk.Frame(pages, style="Card.TFrame", padding="10p")
        frame.columnconfigure(1, weight=1)
        pages.add(frame, text=group)
        if fields is observation and not catalog:
            ttk.Label(frame, style="Card.TLabel", text=label(
                "连接后可调整模型设置", "Connect to adjust model settings")).grid(
                    row=len(fields), column=0, columnspan=2, sticky="w")
        for row, (key, title, choices) in enumerate(fields):
            ttk.Label(frame, text=title, style="Card.TLabel").grid(row=row, column=0, sticky="w")
            if key in ("language", "microphone"):
                source = settings
            elif hasattr(settings.local, key):
                source = settings.local
            else:
                source = current
            value = getattr(source, key)
            if choices is None:
                flag = tk.BooleanVar(frame, value)
                control = ttk.Checkbutton(frame, text=title, variable=flag, style="Switch.TCheckbutton",
                                          command=lambda k=key, v=flag: on_change(k, v.get()))
                control.grid(row=row, column=1, sticky="e", pady="4p")
            else:
                control = ttk.Combobox(frame, values=tuple(choices), state="readonly", width=28)
                control.grid(row=row, column=1, sticky="ew", padx=("16p", 0), pady="3p")
                if value in choices.values():
                    control.current(tuple(choices.values()).index(value))
            if (choices is None or choices) and (source is not current or key in catalog.editable):
                if choices is not None:
                    control.bind("<<ComboboxSelected>>",
                                 lambda event, k=key, opts=choices: on_change(k, opts[event.widget.get()]))
                controls.append(control)
            else:
                control.configure(state="disabled")
    return pages, controls
