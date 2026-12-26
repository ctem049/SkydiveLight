"""Opt-in, isolated target for native capture and cross-process input tests."""
import sys

import AppKit as A
import Quartz as Q


class TestWindow(A.NSWindow):
    def canBecomeKeyWindow(self):
        return True


class Board(A.NSView):
    def acceptsFirstResponder(self):
        return True

    def isFlipped(self):
        return True

    def drawRect_(self, rect):
        A.NSColor.blueColor().set()
        A.NSRectFill(self.bounds())
        A.NSColor.whiteColor().set()
        for x in (150, 490):
            A.NSBezierPath.bezierPathWithOvalInRect_(((x-25, 135), (50, 50))).fill()
        A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            ((70, 230), (500, 60)), 10, 10).fill()
        attrs = {A.NSFontAttributeName: A.NSFont.systemFontOfSize_(22),
                 A.NSForegroundColorAttributeName: A.NSColor.blackColor()}
        A.NSString.stringWithString_(self.content + "│").drawAtPoint_withAttributes_((88, 247), attrs)

    def mouseDown_(self, event):
        self.report_event_("down", event)

    def mouseDragged_(self, event):
        self.report_event_("drag", event)

    def mouseUp_(self, event):
        self.report_event_("up", event)

    def keyDown_(self, event):
        if self.tagged_(event):
            print("text", event.characters(), flush=True)
            self.content += event.characters() or ""
            self.setNeedsDisplay_(True)

    def scrollWheel_(self, event):
        if self.tagged_(event):
            print("scroll", event.phase(), round(event.scrollingDeltaY()), round(event.scrollingDeltaX()), flush=True)

    def tagged_(self, event):
        return Q.CGEventGetIntegerValueField(event.CGEvent(), Q.kCGEventSourceUserData) == self.marker

    def report_event_(self, name, event):
        if self.tagged_(event):
            p = self.convertPoint_fromView_(event.locationInWindow(), None)
            print(name, round(p.x), round(p.y), flush=True)


if __name__ == "__main__":
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
    window = TestWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((200, 300), (640, 360)), A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable,
        A.NSBackingStoreBuffered, False)
    window.setTitle_("skydivelight input test")
    view = Board.alloc().initWithFrame_(((0, 0), (640, 360)))
    view.marker = int(sys.argv[1])
    view.content = ""
    window.setContentView_(view)
    window.makeFirstResponder_(view)
    window.center()
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    print(window.windowNumber(), flush=True)
    app.run()
