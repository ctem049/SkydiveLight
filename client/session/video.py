"""One target and increasing source identities across temporary video restarts."""
from collections import deque
from contextlib import aclosing

from ..media.streams import managed_stream


class VideoSender:
    def __init__(self, grant, desktop, monitors):
        self.grant, self.desktop = grant, desktop
        self.monitors = tuple(monitors)
        self._check_target = getattr(desktop, "check_target", None)
        if grant.video and not self.monitors:
            raise ValueError("missing capture bounds")
        self.blocked = False
        self.minimized = self.ended = False
        self._floor_ns = -1
        self.last_frame = None
        self._gap = -1
        self._confirmed = -1
        self._recovering = deque(maxlen=256)

    @property
    def _last(self):
        return self.last_frame.seq if self.last_frame is not None else -1

    def invalidate(self):
        self.blocked = True
        self._recovering.clear()

    def set_minimized(self, minimized, now):
        if self.minimized == minimized:
            return False
        self.minimized = minimized
        if minimized:
            self.invalidate()
            self._floor_ns = now
            if self.gap(self._last) and self.grant.input:
                self.desktop.input.video_gap(self._last)
        return True

    def gap(self, seq):
        if seq < self._confirmed or seq <= self._gap:
            return False
        self._gap = seq
        return True

    def confirm(self, seq):
        """An old decode can neither undo a gap nor reauthorize a reopened source."""
        if (self.minimized or type(seq) is not int or not max(self._gap, self._confirmed) < seq <= self._last
                or self.blocked and seq not in self._recovering):
            return False
        self._confirmed = seq
        self.blocked = False
        self._recovering.clear()
        return True

    def _bind_video(self, ref):
        if ref.scope != self.grant.scope or ref.seq <= self._last:
            raise PermissionError("foreign or stale capture")
        if self._check_target is not None:
            self._check_target()
        if self.grant.input:
            rect = self.desktop.capture.rect_for(ref)
            if not rect:
                raise PermissionError("missing frame geometry")
            if len(self.monitors) == 1:
                monitors = (rect,)
                x, y, right, bottom = self.monitors[0]
                if (right - x, bottom - y) != (ref.width, ref.height):
                    raise PermissionError("capture size changed")
            else:
                left, top, right, bottom = zip(*self.monitors)
                if rect != (min(left), min(top), max(right), max(bottom)):
                    raise PermissionError("desktop layout changed")
                monitors = self.monitors
            if not self.desktop.input.bind(ref, monitors):
                raise PermissionError("frame rejected by executor")
        self.last_frame = ref

    async def _visible(self, frames):
        async for ref, raw in frames:
            if not self.minimized and ref.captured_ns > self._floor_ns:
                yield ref, raw

    async def _packets(self, link, stopped):
        encoder = self.desktop.encoder
        async with managed_stream(self.desktop.capture.frames(self.grant)) as frames:
            while not stopped():
                packets = encoder.video(self._visible(frames), feedback=getattr(link, "video_feedback", None))
                async with managed_stream(packets):
                    async for packet in packets:
                        if self.minimized or packet.frame.captured_ns <= self._floor_ns:
                            # Minimized during encode. Discard the unsent reference
                            # chain, keeping the same authorized capture stream.
                            break
                        yield packet
                    else:
                        return

    async def send(self, link, stopped, sent, deliver):
        async with aclosing(self._packets(link, stopped)) as packets:
            async for packet in packets:
                if stopped():
                    return
                ref = packet.frame
                self._bind_video(ref)
                if self.blocked:
                    self._recovering.append(ref.seq)
                delivered = await deliver(link, "video", packet)
                if delivered is False:
                    return
                if delivered is None:
                    self.invalidate()
                    if self.gap(ref.seq) and self.grant.input:
                        self.desktop.input.video_gap(ref.seq)
                    continue
                if not self.blocked:
                    sent()
