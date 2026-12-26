"""Human-readable receipt reasons. Never pass driver text, key names or titles through."""

import re

# The English sentence is also the reason on the existing receipt wire.
REFUSALS = {
    "unmapped_key": ("key unavailable on this device", "此设备不支持该按键"),
    "clipboard_changed": ("clipboard changed before paste", "粘贴前剪贴板已变化"),
    "dpi_setup": ("DPI setup failed", "无法设置屏幕缩放"),
    "screen_query": ("display query failed", "无法读取显示器布局"),
    "layout_changed": ("display layout changed", "显示器布局已改变"),
    "no_foreground": ("no foreground window", "当前没有前台窗口"),
    "owner_query": ("window owner query failed", "无法确认窗口归属"),
    "focus_query": ("focus query failed", "无法查询输入焦点"),
    "focus_scope": ("focus outside authorized target", "焦点不在授权范围内"),
    "window_scope": ("window no longer authorized", "窗口已不在授权范围内"),
    "window_bounds": ("window bounds unavailable", "无法确认窗口边界"),
    "capture_scope": ("capture target changed", "共享目标已改变"),
    "cursor_query": ("cursor position unavailable", "无法读取光标位置"),
    "point_scope": ("pointer outside authorized area", "光标或目标超出授权范围"),
    "hit_scope": ("another window covers target", "目标被其他窗口遮挡"),
    "modifier_busy": ("physical modifier held", "修饰键正被占用"),
    "system_busy": ("system key held", "系统键正被占用"),
    "button_busy": ("mouse button already pressed", "鼠标按键正被占用"),
    "key_busy": ("physical key already pressed", "目标按键正被占用"),
    "already_owned": ("control already held", "助手已按住该键"),
    "not_owned": ("control not held by this session", "助手未持有该键，可能已松开"),
    "shortcut_conflict": ("protected shortcut", "组合键受保护"),
    "no_authority": ("input permission missing", "未取得输入权限"),
    "os_rejected": ("OS accepted no input events", "系统拒收输入事件"),
    "device_refused": ("device refused without a diagnostic code", "设备拒绝且未提供原因码"),
}
REFUSAL_CODES = {v[0]: k for k, v in REFUSALS.items()}
TIMING_ERRORS = frozenset((
    "action budget exceeded", "event capacity", "control already held",
    "control not held by this session", "protected shortcut", "protected launcher shortcut",
))
_MESSAGES = dict(REFUSALS.values())
_MESSAGES.update({
    "queue cleared by model": "模型已取消之前的输入",
    "queue cleanup uncertain": "无法确认输入队列和按键已清理",
    "action budget exceeded": "动作时长或事件数超限",
    "event capacity": "定时事件队列已满",
    "protected launcher shortcut": "启动快捷键受保护",
    "invalid timed sequence": "动作时间顺序无效",
    "input target changed": "执行过程中输入焦点改变",
    "previous input in program failed": "同组前一步执行失败",
    "missing previous input in program": "缺少同组前一步",
    "superseded timer": "定时释放已被新操作取代",
    "released early": "定时按键已提前释放",
    "release requested": "收到释放指令",
    "release ownership changed": "按键归属已改变",
    "release state unknown": "无法确认按键释放结果",
    "newer input retained": "保留了较新的输入",
    "video gap": "画面流中断",
    "observation expired": "动作依据画面已过期",
    "action expired": "动作已超过执行期限",
    "input stopped": "本地输入已暂停或撤权",
    "device result unknown": "系统未确认输入结果，请勿重复操作",
    "input worker fault": "本机输入线程异常",
    "input state unknown, authorization ended": "未能确认按键释放，授权已结束",
    "hold or shortcut conflict": "按键状态或组合键冲突",
    "conflicting or uncertain hold": "重复按下、未持有或持键状态不确定",
    "uncertain modifier or button state": "无法确认修饰键或鼠标键状态",
    "release before batch boundary": "动作组结束前应释放按键",
    "ordinary key requires a timed tap": "此按键需要指定抬起时间",
    "unbalanced hold": "未授权跨动作持键，需要配对松开",
    "keyboard delivery unknown: missing system callback; do not replay": "未收到系统键盘回调，按键是否生效未知，请勿重复发送",
    "input queue full": "输入队列已满",
    "invalid device action": "设备动作参数无效",
    "unauthorized or unbound frame": "画面未授权或已失效",
    "missing start or invalid phase": "动作缺少开始标记或阶段无效",
    "invalid action number": "动作序号无效",
    "ordered action number required": "动作缺少顺序编号",
    "retired action, receipt unavailable": "历史回执已过期",
    "conflicting action replay, not executed": "重复动作内容不一致，未重放",
    "action conflict ignored": "已忽略冲突动作",
    "typing conflict": "输入片段冲突",
    "typing cut": "流式输入被新观察打断",
    "typing stopped": "输入已停止",
    "typing capacity exceeded": "输入文本超出缓冲区",
    "invalid typing fragment": "输入片段无效",
    "typing offset or policy conflict": "输入位置或策略不一致",
    "previous typing timed out, reassess input": "前一次输入已超时",
    "typing timed out, reassess input": "等待后续输入超时",
    "typing timeout history full, renew input authorization": "输入超时记录已满，请重新授权",
})


def refusal_reason(error):
    return REFUSALS[error.code][0]


def hold_reason(error):
    reason = str(error)
    return reason if reason in _MESSAGES else "hold or shortcut conflict"


def timing_reason(error):
    message = str(error)
    return message if message in TIMING_ERRORS else "invalid timed sequence"


def localized(reason, label):
    if m := re.fullmatch(r"same key busy: projected wait ([0-9]+) ms exceeds ([0-9]+) ms", reason):
        return label(f"同键排队预计 {m[1]} 毫秒，超过 {m[2]} 毫秒上限，本次未发送", reason)
    if reason.startswith("moveBy limited at display edge"):
        return label("相对移动已到屏幕边缘", "Relative move reached the display edge")
    text = _MESSAGES.get(reason.removesuffix(" action conflict ignored"))
    if text:
        return label(text, reason)
    return label("设备未提供可识别的原因", "Device provided no recognized reason")
