"""The Permissions window checks local access without issuing session grants."""
import AppKit as A
import Quartz as Q
import objc

from client.platform.macos.bridge import native

# Settings anchors are a convenience. Always display the manual route as well.
ROWS = (
    (("屏幕录制", "Screen Recording"), ("共享已选窗口或显示器", "Share a window or display"), "ScreenCapture", "rectangle.on.rectangle"),
    (("辅助功能", "Accessibility"), ("键鼠控制和窗口焦点检查", "Control input and check focus"), "Accessibility", "cursorarrow.click"),
    (("输入监控", "Input Monitoring"), ("手动操作时让助手暂停", "Pause during manual input"), "ListenEvent", "keyboard"),
    (("麦克风", "Microphone"), ("使用语音指令时需要", "Use voice commands"), "Microphone", "mic"),
)
READY = "已授权"
PENDING = "未授权"
PARTIAL = "仅键鼠"
UNKNOWN = "检查失败"
STATUS_EN = {READY: "Granted", PENDING: "Not granted", PARTIAL: "Input only", UNKNOWN: "Check failed",
             "未请求": "Not requested", "受限制": "Restricted", "已拒绝": "Denied"}
RESET_COMMAND = "tccutil reset All org.skydivelight.desktop"
WIDTH, HEIGHT = 594, 484


def statuses():
    checks = (Q.CGPreflightScreenCaptureAccess, Q.CGPreflightPostEventAccess, Q.CGPreflightListenEventAccess)
    result = []
    for index, check in enumerate(checks):
        try:
            value = READY if check() else PENDING
            # Posting events and inspecting focused windows are separate
            # approvals. They can resolve to different builds after an update.
            if index == 1 and value == READY and not native().skydivelight_accessibility(0):
                value = PARTIAL
            result.append(value)
        except Exception:
            result.append(UNKNOWN)
    try:
        result.append({0: "未请求", 1: "受限制", 2: "已拒绝", 3: READY}.get(native().skydivelight_audio_status(), UNKNOWN))
    except Exception:
        result.append(UNKNOWN)
    return tuple(result)


def request_control():
    if not native().skydivelight_accessibility(0):
        native().skydivelight_accessibility(1)
    elif not Q.CGPreflightPostEventAccess():
        Q.CGRequestPostEventAccess()


def request(index):
    actions = (Q.CGRequestScreenCaptureAccess, request_control, Q.CGRequestListenEventAccess,
               lambda: native().skydivelight_audio_permission(1))
    actions[index]()


def open_settings(index):
    base = "x-apple.systempreferences:com.apple.preference.security?Privacy"
    workspace = A.NSWorkspace.sharedWorkspace()
    for link in (base + "_" + ROWS[index][2], base):
        if workspace.openURL_(A.NSURL.URLWithString_(link)):
            return True
    return False


class AccessBackground(A.NSView):
    def drawRect_(self, rect):
        A.NSColor.windowBackgroundColor().set()
        A.NSRectFill(rect)
        A.NSColor.controlBackgroundColor().set()
        A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            ((14, HEIGHT-336), (WIDTH-28, 256)), 12, 12).fill()


class AccessWindow(A.NSObject):
    @objc.python_method
    def setup(self, owner):
        self.owner = owner
        self.ui = owner.ui
        self.rows = []
        self.previous = None
        win = self.window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (WIDTH, HEIGHT)), A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable,
            A.NSBackingStoreBuffered, False)
        win.setReleasedWhenClosed_(False)
        self.ui.bind(win.setTitle_, "skydivelight · 系统权限", "skydivelight · Permissions")
        win.setContentView_(AccessBackground.alloc().initWithFrame_(((0, 0), (WIDTH, HEIGHT))))
        win.center()
        self.label("系统权限", "Permissions", 24, 18, 240, 21, True)
        self.label("按需授权。检查权限不会开始共享，也不会开启麦克风。",
                   "Checking permissions won’t start sharing or turn on the microphone.", 25, 52, 544, 13)
        for i, (title, detail, _, symbol) in enumerate(ROWS):
            y = 88 + i * 64
            if i:
                divider = A.NSBox.alloc().init()
                divider.setBoxType_(A.NSBoxSeparator)
                self.add(divider, 25, y-8, 544, 1)
            icon = A.NSImageView.alloc().init()
            icon.setImage_(A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None))
            self.ui.bind(icon.setAccessibilityLabel_, *title)
            icon.setContentTintColor_(A.NSColor.secondaryLabelColor())
            self.add(icon, 24, y+10, 28, 28)
            self.label(*title, 62, y+1, 184, 14, True)
            self.label(*detail, 62, y+24, 184, 12)
            state = self.label("", "", 250, y+11, 104, 13, True)
            self.ui.bind(state.setAccessibilityLabel_, title[0] + "授权状态", title[1] + " permission status")
            button = self.button("请求授权", "Request", "requestAccess:", i, 354, y+8, 94)
            self.button("打开设置", "Open Settings", "openSettings:", i, 448, y+8, 124)
            self.rows.append((state, button))
        self.note = self.label("", "", 25, 348, 544, 12)
        self.label("如果更新软件，请在「终端」执行以下命令后重新授权。",
                   "After an update, run this command in Terminal to reset and grant access again.", 25, 375, 544, 13)
        command = self.label(RESET_COMMAND, RESET_COMMAND, 25, 403, 375, 13)
        command.setFont_(A.NSFont.monospacedSystemFontOfSize_weight_(13, A.NSFontWeightRegular))
        command.setTextColor_(A.NSColor.labelColor())
        command.setSelectable_(True)
        self.button("复制命令", "Copy Command", "copyCommand:", -1, 433, 396, 139)
        self.label("系统设置 → 隐私与安全性", "System Settings → Privacy & Security", 25, 446, 300, 12)
        self.button("重新检查", "Recheck", "recheck:", -1, 365, 439, 104)
        self.button("完成", "Done", "done:", -1, 470, 439, 101).setKeyEquivalent_("\r")

    @objc.python_method
    def add(self, item, x, top, width, height):
        item.setFrame_(((x, HEIGHT-top-height), (width, height)))
        self.window.contentView().addSubview_(item)
        return item

    @objc.python_method
    def label(self, zh, en, x, top, width, size, bold=False):
        label = A.NSTextField.labelWithString_("")
        self.ui.bind(label.setStringValue_, zh, en)
        label.setFont_((A.NSFont.boldSystemFontOfSize_ if bold else A.NSFont.systemFontOfSize_)(size))
        if not bold:
            label.setTextColor_(A.NSColor.secondaryLabelColor())
        return self.add(label, x, top, width, size+9)

    @objc.python_method
    def button(self, zh, en, action, tag, x, top, width):
        button = A.NSButton.buttonWithTitle_target_action_("", self, action)
        self.ui.bind(button.setTitle_, zh, en)
        button.setTag_(tag)
        if tag >= 0:
            title = ROWS[tag][0]
            self.ui.bind(button.setAccessibilityLabel_, title[0] + " " + zh, en + " · " + title[1])
        return self.add(button, x, top, width, 32)

    @objc.python_method
    def show(self):
        self.recheck_(None)
        self.window.makeKeyAndOrderFront_(None)
        A.NSApp.activateIgnoringOtherApps_(True)

    def recheck_(self, sender):
        current = statuses()
        for (state, button), value in zip(self.rows, current):
            self.ui.bind(state.setStringValue_, value, STATUS_EN[value])
            state.setTextColor_(A.NSColor.systemGreenColor() if value == READY else A.NSColor.labelColor())
            button.setEnabled_(value in (PENDING, PARTIAL, "未请求"))
        if current[1] == PARTIAL:
            self.ui.bind(self.note.setStringValue_, "单窗口和单显示器控制需要辅助功能。若已打开，请移除并重新添加 skydivelight。",
                         "For window or display control, enable Accessibility or remove and re-add skydivelight.")
        else:
            self.ui.bind(self.note.setStringValue_, "更改后请重新检查。若系统要求重启，请从菜单栏退出 skydivelight 再打开。",
                         "Recheck after changes. If prompted, quit skydivelight from the menu bar and reopen it.")
        if sender is not None or self.previous is not None and self.previous != current:
            self.owner.refresh_access_devices()
        self.previous = current

    def requestAccess_(self, sender):
        index = sender.tag()
        try:
            request(index)
        except Exception:
            self.ui.bind(self.note.setStringValue_, "无法打开授权请求，请点击对应的「打开设置」。",
                         "Could not request access. Click Open Settings for this permission.")
            return
        self.recheck_(None)
        if self.previous[index] not in (READY, PARTIAL):
            self.ui.bind(self.note.setStringValue_, "若未出现授权提示，请点「打开设置」并允许 skydivelight，然后重新检查。",
                         "If no prompt appears, click Open Settings, allow skydivelight and recheck.")

    def openSettings_(self, sender):
        if not open_settings(sender.tag()):
            zh, en = ROWS[sender.tag()][0]
            self.ui.bind(self.note.setStringValue_, f"请手动打开「系统设置 → 隐私与安全性 → {zh}」。",
                         f"Open System Settings → Privacy & Security → {en}.")

    def copyCommand_(self, sender):
        board = A.NSPasteboard.generalPasteboard()
        board.clearContents()
        copied = board.setString_forType_(RESET_COMMAND, A.NSPasteboardTypeString)
        if copied:
            self.ui.bind(self.note.setStringValue_, "已复制命令。执行后需重新授权 skydivelight。",
                         "Command copied. Grant access again after running it.")
        else:
            self.ui.bind(self.note.setStringValue_, "复制失败，请手动选中命令复制。",
                         "Copy failed. Select the command and copy it manually.")

    def done_(self, sender):
        self.window.orderOut_(None)
