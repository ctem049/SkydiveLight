import ApplicationServices
import Foundation

@_cdecl("skydivelight_accessibility")
public func accessibility(_ request: Int32) -> Int32 {
    if request == 0 { return AXIsProcessTrusted() ? 1 : 0 }
    let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
    return AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary) ? 1 : 0
}

// During window capture macOS can stack an extra sharing indicator in front of
// the document, owned by the same PID. WindowServer order is not keyboard focus.
private func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
    var result: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name as CFString, &result) == .success else { return nil }
    return result
}

private func frame(_ window: AXUIElement) -> [Int32]? {
    var origin = CGPoint.zero
    var size = CGSize.zero
    guard let p = attribute(window, kAXPositionAttribute), CFGetTypeID(p) == AXValueGetTypeID(),
          let s = attribute(window, kAXSizeAttribute), CFGetTypeID(s) == AXValueGetTypeID(),
          AXValueGetValue(p as! AXValue, .cgPoint, &origin),
          AXValueGetValue(s as! AXValue, .cgSize, &size),
          size.width > 0, size.height > 0 else { return nil }
    let values = [origin.x, origin.y, origin.x + size.width, origin.y + size.height]
    let rect = values.compactMap { Int32(exactly: $0.rounded(.toNearestOrEven)) }
    return rect.count == 4 ? rect : nil
}

@_cdecl("skydivelight_focused_frame")
public func focusedFrame(_ pid: Int32, _ output: UnsafeMutablePointer<Int32>) -> Int32 {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.15)
    guard attribute(app, kAXFrontmostAttribute) as? Bool == true,
          let window = attribute(app, kAXFocusedWindowAttribute),
          CFGetTypeID(window) == AXUIElementGetTypeID(),
          let rect = frame(window as! AXUIElement) else { return 0 }
    for (index, value) in rect.enumerated() { output[index] = value }
    return 1
}

// Called once, on the initial handoff from the active skydivelight panel. Never
// take focus back while a session is running or guess between matching windows.
@_cdecl("skydivelight_raise_window")
public func raiseWindow(_ pid: Int32, _ bounds: UnsafePointer<Int32>) -> Int32 {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.15)
    let rect = Array(UnsafeBufferPointer(start: bounds, count: 4))
    guard let windows = attribute(app, kAXWindowsAttribute) as? [AXUIElement] else { return 0 }
    let matches = windows.filter { frame($0) == rect }
    guard matches.count == 1,
          AXUIElementPerformAction(matches[0], kAXRaiseAction as CFString) == .success,
          AXUIElementSetAttributeValue(app, kAXFrontmostAttribute as CFString, kCFBooleanTrue) == .success
          else { return 0 }
    return 1
}
