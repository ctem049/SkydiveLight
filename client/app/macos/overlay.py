"""Pass-through annotation surface. Source pixels are relative to this grant."""
from math import atan2, cos, sin

import AppKit as A
from client.app._display import Picture
from .session import project_picture


class Ink(A.NSView):
    def isFlipped(self):
        return True

    def drawRect_(self, dirty):
        A.NSColor.clearColor().set()
        A.NSRectFillUsingOperation(dirty, A.NSCompositingOperationCopy)
        w, h = self.bounds().size
        for mark in self.picture.marks:
            color = A.NSColor.colorWithSRGBRed_green_blue_alpha_(
                *(int(mark.color[i:i+2], 16)/255 for i in (1, 3, 5)), .96)
            color.set()
            pts = mark.points
            x, y = pts[0]
            u, v = pts[-1]
            box = ((min(x, u), min(y, v)), (abs(u-x), abs(v-y)))
            if mark.shape == "box":
                path = A.NSBezierPath.bezierPathWithRect_(box)
            elif mark.shape == "circle":
                path = A.NSBezierPath.bezierPathWithOvalInRect_(box)
            else:
                path = A.NSBezierPath.bezierPath()
                path.moveToPoint_(pts[0])
                for pt in pts[1:]:
                    path.lineToPoint_(pt)
                if mark.shape == "arrow":
                    angle = atan2(v-y, u-x)
                    for a in (angle-.5, angle+.5):
                        path.moveToPoint_((u, v))
                        path.lineToPoint_((u-14*cos(a), v-14*sin(a)))
            path.setLineWidth_(3)
            path.stroke()
            if mark.text:
                A.NSString.stringWithString_(mark.text).drawAtPoint_withAttributes_(
                    (x, max(y-23, 0)), {A.NSForegroundColorAttributeName: color,
                                        A.NSBackgroundColorAttributeName: A.NSColor.blackColor(),
                                        A.NSFontAttributeName: A.NSFont.boldSystemFontOfSize_(16)})
        if self.picture.captions:
            width = min(760, w-16)
            text = A.NSString.stringWithString_("\n".join(self.picture.captions)[-144:])
            attrs = {A.NSForegroundColorAttributeName: A.NSColor.whiteColor(),
                     A.NSFontAttributeName: A.NSFont.systemFontOfSize_(18)}
            A.NSColor.colorWithWhite_alpha_(.08, .87).set()
            rect = (((w-width)/2, max(0, h-116)), (width, 90))
            A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 14, 14).fill()
            text.drawInRect_withAttributes_(A.NSInsetRect(rect, 14, 9), attrs)


class Overlay:
    def __init__(self, mapping):
        self.mapping, self.layers = mapping, []
        height = A.NSScreen.screens()[0].frame().size.height
        try:
            for surface in mapping.target.surfaces:
                self._add(surface.bounds, height)
        except Exception:
            self.close()
            raise

    def _add(self, bounds, height):
        x, y, right, bottom = bounds
        w, h = right-x, bottom-y
        win = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((x, height-bottom), (w, h)), A.NSWindowStyleMaskBorderless, A.NSBackingStoreBuffered, False)
        win.setReleasedWhenClosed_(False)
        win.setOpaque_(False)
        win.setBackgroundColor_(A.NSColor.clearColor())
        win.setIgnoresMouseEvents_(True)
        win.setHasShadow_(False)
        win.setLevel_(A.NSStatusWindowLevel)
        win.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces |
                                   A.NSWindowCollectionBehaviorFullScreenAuxiliary)
        ink = Ink.alloc().initWithFrame_(((0, 0), (w, h)))
        ink.picture = Picture()
        win.setContentView_(ink)
        self.layers.append((win, ink))

    def refresh(self, picture):
        visible = []
        for (window, ink), layer in zip(self.layers, project_picture(self.mapping, picture)):
            if ink.picture != layer:
                ink.picture = layer
                ink.setNeedsDisplay_(True)
                if layer.marks or layer.captions:
                    window.orderFrontRegardless()
                    window.displayIfNeeded()
                else:
                    window.orderOut_(None)
            if window.isVisible() and window.occlusionState() & A.NSWindowOcclusionStateVisible:
                visible.extend(mark.uid for mark in layer.marks)
        return tuple(visible)

    def close(self):
        for window, _ in self.layers:
            window.close()
        self.layers.clear()
