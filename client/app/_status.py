"""Bilingual session status for local views. No device or toolkit imports."""
from dataclasses import dataclass
from time import monotonic

from shared.events import Grant
from ..input.reasons import localized
from ._session import Status


_LOCAL_SETUP = {
    "setup.timeout.opening": ("建立连接超时，请重新开始。", "Connection setup timed out. Start again."),
    "setup.timeout.control": ("控制通道连接超时，请检查服务地址和网络。", "Control connection timed out. Check the address and network."),
    "setup.timeout.gather": ("本机获取媒体地址超时，请检查网络接口。", "Media address discovery timed out. Check network interfaces."),
    "setup.timeout.answer": ("等待服务端媒体协商响应超时。", "Timed out waiting for the server's media answer."),
    "setup.timeout.media": ("控制已连通，WebRTC 媒体连接超时。请检查 UDP 或中继。", "Control connected. WebRTC timed out. Check UDP or relay access."),
    "setup.timeout.confirm": ("媒体已连通，等待服务端就绪确认超时。", "Media connected. Server readiness confirmation timed out."),
    "setup.controls": ("本机控制监听异常，已停止连接。", "Local controls failed. Connection stopped."),
    "setup.paused": ("连接期间收到暂停信号，已停止连接。", "Pause received during setup. Connection stopped."),
    "setup.stopped": ("连接期间收到本机停止信号。", "Local stop received during setup."),
}

_SETUP = {
    "desktop.denied": ("本次共享权限未获批准", "Sharing request denied"),
    "desktop.profile": ("连接协议不兼容", "Incompatible connection profile"),
    "desktop.platform": ("此连接不支持当前系统", "This connection does not support this platform"),
    "desktop.actions": ("此连接不支持所选操作方式", "Selected input mode is unsupported"),
    "desktop.audio": ("语音识别暂不可用", "Speech recognition unavailable"),
    "desktop.settings": ("当前设置不受支持", "Unsupported settings"),
    "desktop.geometry": ("请检查共享范围和画面比例", "Check the capture target and scale"),
    "desktop.codec": ("音视频格式不兼容", "Incompatible media format"),
    "desktop.stale": ("授权已过期，请重新开始", "Authorization expired. Start a new session."),
    "desktop.busy": ("会话仍在使用中", "Session already in use"),
    "desktop.unavailable": ("服务暂不可用", "Service temporarily unavailable"),
}


def _end_message(state, label):
    if message := _SETUP.get(state.error) or _LOCAL_SETUP.get(state.error):
        return label(*message)
    reasons = {
        "remote": ("远端已断开连接", "Remote peer disconnected"),
        "connection": ("连接中断", "Connection lost"),
        "video": ("画面传输异常", "Video stream failed"),
        "audio": ("音频传输异常", "Audio stream failed"),
        "queue": ("传输队列已满", "Transport queue full"),
        "timeout": ("会话超时，请检查连接。", "Session timed out. Check the connection."),
    }
    if state.error == "RevokeError":
        return label("停止回调异常，请核查设备状态。", "Stop failed. Check device state.")
    if state.end_reason in reasons:
        return label(*reasons[state.end_reason])
    if state.end_reason == "local":
        return label("已在本机停止共享", "Sharing stopped locally")
    if state.error == "PermissionError":
        return label("授权已撤销或连接被拒绝。", "Permission revoked or connection refused.")
    if state.error == "TimeoutError":
        return label(*reasons["timeout"])
    if state.error in ("ConnectionError", "ConnectionResetError", "BrokenPipeError"):
        return label(*reasons["connection"])
    if state.error:
        return label("会话异常结束", "Session failed")
    return label("已停止共享", "Sharing stopped")


@dataclass(frozen=True, slots=True)
class ControlHints:
    """Localized descriptions supplied by the actual local control surface."""
    stop: tuple[str, str] = ("在本机停止共享", "Stop sharing locally")
    edit: tuple[str, str] = ("在本机取消改令或确认并继续", "Discard or confirm the edit locally")
    resume: tuple[str, str] = ("已暂停", "Paused")


def session_summary(zh: bool, grant: Grant, state: Status, elapsed: float,
                    hints: ControlHints = ControlHints()) -> tuple[str, str]:
    def label(cn, en):
        return cn if zh else en

    video = {
        "live": label("正在共享", "Sharing screen"),
        "starting": label("等待共享", "Starting video"),
        "sent": label("画面已发送，等待接收", "Waiting for the first decoded frame"),
        "stalled": label("画面未送达，正在等待恢复", "Video stalled, waiting for a fresh frame"),
        "off": label("未共享", "Video off"),
        "ended": label("视频采集已中断，请停止后重新共享", "Video capture ended. Stop and restart sharing."),
        "recovering": label("正在恢复共享", "Restoring video"),
        "minimized": label("共享窗口已最小化", "Shared window minimized"),
        "unavailable": label("共享不可用", "Video unavailable"),
        "error": label("共享异常", "Video error"),
    }
    audio = {
        "live": label("录音中，可以说话", "Mic recording, ready for speech"),
        "starting": label("麦克风启动中", "Starting mic"),
        "off": label("麦克风关闭", "Mic off"),
        "ended": label("录音中断", "Audio ended"),
        "recovering": label("正在恢复录音", "Restoring audio"),
        "unavailable": label("语音识别不可用", "Speech recognition unavailable"),
        "error": label("录音异常", "Audio error"),
    }
    facts = [video[state.video], audio.get(state.audio, audio["error"])]
    if grant.audio and state.audio == "live" and state.level is not None:
        facts.append(label("音量", "Level") + f" {state.level}%")
    if not grant.audio:
        facts.append(label("无语音输入", "No voice input"))
    if state.paused:
        if state.video == "live" and grant.input and not state.stopping and not state.error:
            facts.append(label(*hints.resume))
        else:
            facts.append(label("已暂停", "Paused"))
    if state.manual:
        facts.append(label("手动接管", "Manual control"))
    if not grant.input:
        facts.append(label("仅观看", "View only"))
    elif grant.input and not state.paused and not state.manual:
        facts.append(label("已授权键鼠", "Input allowed"))
    if state.error:
        facts.append(label("停手异常，请核查设备", "Stop error, check devices"))
    elif state.stopping:
        facts.append(label("停止中", "Stopping"))
    stats = [f"{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}"]
    if state.hz is not None:
        stats.append(label("目标", "Target") + f" {state.hz:g} Hz")
    if grant.input:
        stats.append(label("动作完成", "Completed") + f" {state.completed}")
    if state.received is not None:
        stats.append(label("收到", "Received") + f" {state.received}")
    if state.observed is not None:
        stats.append(label("模型采用", "Adopted") + f" {state.observed}")
        if elapsed >= 1:
            stats.append(label("平均", "Avg") + f" {state.observed / elapsed:.2f} Hz")
    stats.append(label(*hints.stop))
    lines = ["  ·  ".join(stats)]
    if grant.input and state.issue_until > monotonic():
        lines.append({
            "partial": label("动作只执行了一部分", "Action partly completed"),
            "unknown": label("动作结果未知，请核对", "Action result unknown. Check the screen."),
            "cancelled": label("动作已取消", "Action cancelled"),
            "not_sent": label("动作未发出", "Action skipped"),
            "failed": label("动作执行失败", "Action failed"),
        }[state.input_issue] + " · " + localized(state.input_reason, label))
    if grant.audio and (state.notice_until > monotonic() or state.paused and state.voice_notice == "saved"):
        if state.voice_notice == "incomplete":
            lines.append(label("这句话没听完整，请再说一次。", "Speech cut out. Please repeat."))
        elif state.voice_notice == "saved" and state.paused:
            lines.append(label("待确认　", "Pending  ") + state.speech_tail)
            if not grant.video or state.video not in ("recovering", "minimized", "ended", "error"):
                lines.append(label(*hints.edit))
        elif state.voice_notice in ("listening", "final") and state.speech_tail:
            lines.append((label("已听到　", "Heard  ") if state.voice_notice == "final" else
                          label("识别中　", "Listening  ")) + state.speech_tail)
    for reply in sorted(state.speech_ack, key=lambda r: r.elapsed_ms)[-2:]:
        ms = reply.elapsed_ms
        elapsed_time = f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"
        kind = label("提前回执", "Early receipt") if reply.event.early else label("结算回执", "Turn receipt")
        lines.append(label("语音", "Voice") +
                     f" #{reply.number} v{reply.event.speech_revision}  ·  {kind}  ·  {elapsed_time}")
    return "  ·  ".join(facts), "\n".join(lines)
