"""skydivelight's Windows theme. Loaded once, without opening any device."""

from pathlib import Path

MINT = "#effaf6"
INK = "#182e2b"
TEAL = "#08765c"
MUTED = "#506b65"
LINE = "#cfe4dd"
WHITE = "#ffffff"
LIVE = "#123c35"
PAUSED = "#813e1b"


def _artwork(root, tk):
    # See tools/draw_skin.py. Use native PNG decoding, no image library at runtime.
    sheet = tk.PhotoImage(master=root, file=str(Path(__file__).with_name("skydivelight.png")))
    sizes = (48, 60, 72, 84, 96, 120, 144)
    scale = root.winfo_fpixels("1i") / 96
    size = min(sizes, key=lambda s: abs(s - 48 * scale))
    y = sum(s for s in sizes if s < size)
    icons = {}
    for i, (key, width, height) in enumerate((
        ("bird", 48, 48), ("mic", 24, 26), ("settings", 26, 26), ("normal", 48, 48),
        ("hover", 48, 48), ("pressed", 48, 48), ("disabled", 48, 48), ("dot", 16, 16),
        ("off", 48, 26), ("on", 48, 26), ("locked_off", 48, 26), ("locked_on", 48, 26),
        ("empty", 26, 24), ("checked", 26, 24), ("locked", 26, 24),
    )):
        image = tk.PhotoImage(master=root)
        dx = (size - round(width * size / 48)) // 2
        dy = (size - round(height * size / 48)) // 2
        x = i * size
        image.tk.call(image, "copy", sheet, "-from", x+dx, y+dy, x+size-dx, y+size-dy)
        icons[key] = image
    return icons


def install(root, tk, ttk):
    icons = _artwork(root, tk)
    root.iconphoto(False, icons["bird"])
    root.configure(background=MINT)
    style = ttk.Style(root)
    style.theme_use("clam")
    normal = ("Microsoft YaHei UI", 10)
    bold = (*normal, "bold")
    style.configure(".", font=normal, background=MINT, foreground=INK, focuscolor=TEAL,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    style.configure("Title.TLabel", font=("Microsoft YaHei UI", 14, "bold"))
    style.configure("Brand.TLabel", font=("Microsoft YaHei UI", 12, "bold"))
    style.configure("Sub.TLabel", foreground=MUTED, font=("Microsoft YaHei UI", 9))
    style.configure("Model.TLabel", foreground=TEAL, font=bold)
    style.configure("Ready.TLabel", foreground=INK, font=("Microsoft YaHei UI", 9, "bold"))
    style.configure("Card.TFrame", background=WHITE)
    style.configure("Card.TLabel", background=WHITE)
    style.configure("Detail.TLabel", foreground=MUTED, background=WHITE, font=("Microsoft YaHei UI", 9))
    style.element_create("Check", "image", icons["empty"], ("selected", icons["checked"]),
                         ("disabled", icons["locked"]))
    style.layout("TCheckbutton", [("Checkbutton.focus", {"children": [
        ("Check", {"side": "left"}), ("Checkbutton.label", {"side": "left"})
    ]})])
    style.configure("TCheckbutton", background=WHITE)
    style.map("TCheckbutton", background=[("active", "#eef9f4")], foreground=[("disabled", MUTED)])
    style.element_create("Switch", "image", icons["off"],
                         ("selected", "disabled", icons["locked_on"]), ("disabled", icons["locked_off"]),
                         ("selected", icons["on"]))
    style.layout("Switch.TCheckbutton", [("Checkbutton.focus", {"children": [("Switch", {})]})])
    style.configure("Switch.TCheckbutton", focuscolor=TEAL)
    style.configure("TButton", padding=("8p", "5p"), foreground=TEAL, borderwidth=0,
                    background=MINT, relief="flat", anchor="center", focusthickness=1)
    style.map("TButton", background=[("pressed", "#c3eadd"), ("active", "#d9f3ea")],
              foreground=[("disabled", MUTED)])
    style.configure("Stop.TButton", foreground="#a13324", font=bold)
    style.configure("Link.TButton", font=("Microsoft YaHei UI", 9), padding=3)
    style.configure("Done.TButton", font=bold)
    style.configure("Chrome.TButton", font=("Segoe MDL2 Assets", 10),
                    foreground=MUTED, padding=("5p", "5p"))
    style.configure("Settings.Chrome.TButton", padding=("2p", "5p"))
    style.map("Close.Chrome.TButton", foreground=[("active", "#992e27")],
              background=[("pressed", "#ffc8c0"), ("active", "#ffe3df")])
    size = icons["normal"].width()
    style.element_create("Pill", "image", icons["normal"], ("disabled", icons["disabled"]),
                         ("pressed", icons["pressed"]), ("active", icons["hover"]),
                         border=(size//2-1, 0), sticky="nsew")
    style.layout("Start.TButton", [
        ("Pill", {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [
                ("Button.focus", {"sticky": "ns", "children": [("Button.label", {})]})
            ]})
        ]})
    ])
    style.configure("Start.TButton", foreground=WHITE, focuscolor=WHITE, padding=("20p", "5p"),
                    font=("Microsoft YaHei UI", 12, "bold"))
    style.map("Start.TButton", foreground=[("disabled", WHITE)])
    style.configure("Home.Start.TButton", padding=("1p", "5p"), font=("Microsoft YaHei UI", 11, "bold"))
    style.configure("TNotebook", borderwidth=0, tabmargins=0)
    bar = icons["line"] = tk.PhotoImage(master=root, width=1, height=max(2, size//24))
    bar.put(TEAL, to=(0, 0, 1, bar.height()))
    gap = icons["gap"] = tk.PhotoImage(master=root, width=1, height=bar.height())
    style.element_create("Underline", "image", gap, ("selected", bar), sticky="ew")
    style.layout("TNotebook.Tab", [("Notebook.padding", {"sticky": "nswe", "children": [
        ("Underline", {"side": "bottom", "sticky": "ew"}),
        ("Notebook.focus", {"children": [("Notebook.label", {})]})
    ]})])
    style.configure("TNotebook.Tab", padding=("10p", "5p"), background=MINT,
                    foreground=MUTED, borderwidth=0, expand=0)
    style.map("TNotebook.Tab", padding=[], background=[("selected", WHITE)], foreground=[("selected", TEAL)])
    style.configure("TCombobox", font=normal, padding=("6p", "3p"), arrowsize="10p",
                    arrowcolor=TEAL, bordercolor=LINE, insertcolor=TEAL)
    style.configure("TEntry", padding=("6p", "4p"), fieldbackground=WHITE,
                    bordercolor=LINE, insertcolor=INK, selectbackground=TEAL, selectforeground=WHITE)
    style.map("TEntry", bordercolor=[("focus", TEAL)])
    style.map("TCombobox", fieldbackground=[("disabled", "#f2f6f5"), ("readonly", WHITE)],
              bordercolor=[("focus", TEAL), ("active", TEAL)],
              selectbackground=[("readonly", WHITE)], selectforeground=[("readonly", INK)],
              foreground=[("disabled", MUTED)])
    root.option_add("*TCombobox*Listbox.font", normal)
    root.option_add("*TCombobox.font", normal)
    root.option_add("*TCombobox*Listbox.selectBackground", TEAL)
    return icons
