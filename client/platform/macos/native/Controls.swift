import AppKit
import Carbon

public typealias Notify = @convention(c) (Int32) -> Void
private let hotKeySignature: OSType = 0x736B7964 // "skyd", the Carbon four-character owner code

// Register only for the lifetime of a grant. Physical activity is reduced to
// a boolean locally. No keystrokes, text or pointer positions leave the tap.
private final class Controls {
    let notify: Notify
    let marker: Int64
    var keys: [EventHotKeyRef] = []
    var handler: EventHandlerRef?
    var tap: CFMachPort?
    var timer: Timer?
    var observers: [NSObjectProtocol] = []
    var screenObserver: NSObjectProtocol?
    var quiet: TimeInterval = 0
    var mask: Int32 = 0
    init(_ marker: Int64, _ notify: @escaping Notify) {
        self.marker = marker
        self.notify = notify
    }

    func start(_ manual: Bool) -> Bool {
        let ptr = Unmanaged.passUnretained(self).toOpaque()
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let result = InstallEventHandler(GetApplicationEventTarget(), { _, event, user in
            var key = EventHotKeyID()
            guard let user, let event,
                  GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                    EventParamType(typeEventHotKeyID), nil, MemoryLayout<EventHotKeyID>.size,
                                    nil, &key) == noErr, key.signature == hotKeySignature else {
                return OSStatus(eventNotHandledErr)
            }
            let owner = Unmanaged<Controls>.fromOpaque(user).takeUnretainedValue()
            owner.notify(key.id == 5 ? 3 : Int32(key.id))
            return noErr
        }, 1, &spec, ptr, &handler)
        guard result == noErr else { return false }
        let combo = UInt32(controlKey | optionKey)
        for (idx, pair) in [(kVK_F8, UInt32(0)), (kVK_F9, 0), (kVK_F10, 0),
                            (kVK_F8, combo), (kVK_ANSI_S, combo)].enumerated() {
            var ref: EventHotKeyRef?
            let id = EventHotKeyID(signature: hotKeySignature, id: UInt32(idx+1))
            if RegisterEventHotKey(UInt32(pair.0), pair.1, id, GetApplicationEventTarget(), 0, &ref) == noErr,
               let ref { keys.append(ref); mask |= 1 << idx }
        }
        guard mask & 20 != 0 else { return false }
        let center = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.willSleepNotification, NSWorkspace.sessionDidResignActiveNotification,
                     NSWorkspace.screensDidSleepNotification] {
            observers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                self?.notify(3)
            })
        }
        // Even a same-size display replacement invalidates the original picker identity.
        screenObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in self?.notify(3) }
        if !manual { return true }
        let events: [CGEventType] = [.keyDown, .keyUp, .flagsChanged, .mouseMoved, .scrollWheel,
            .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp, .otherMouseDown, .otherMouseUp,
            .leftMouseDragged, .rightMouseDragged, .otherMouseDragged]
        let bits = events.reduce(CGEventMask(0)) { $0 | (1 << $1.rawValue) }
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
            options: .listenOnly, eventsOfInterest: bits, callback: { _, type, event, user in
                if let user {
                    let owner = Unmanaged<Controls>.fromOpaque(user).takeUnretainedValue()
                    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                        owner.notify(3)
                    } else if event.getIntegerValueField(.eventSourceUserData) != owner.marker {
                        owner.takeover()
                    }
                }
                return Unmanaged.passUnretained(event)
            }, userInfo: ptr) else { return false }
        self.tap = tap
        CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        takeover()
        let tick = Timer(timeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self, self.quiet > 0, ProcessInfo.processInfo.systemUptime >= self.quiet else { return }
            if (0..<128).contains(where: { CGEventSource.keyState(.hidSystemState, key: CGKeyCode($0)) })
                || [CGMouseButton.left, .right, .center].contains(where: {
                    CGEventSource.buttonState(.hidSystemState, button: $0)
                }) { return }
            self.quiet = 0
            self.notify(6)
        }
        timer = tick
        RunLoop.main.add(tick, forMode: .common)
        return true
    }

    func takeover() {
        let enter = quiet == 0
        quiet = ProcessInfo.processInfo.systemUptime + 1
        if enter { notify(5) }
    }

    func stop() {
        timer?.invalidate()
        if let screenObserver { NotificationCenter.default.removeObserver(screenObserver) }
        if let tap { CFMachPortInvalidate(tap) }
        for key in keys { UnregisterEventHotKey(key) }
        if let handler { RemoveEventHandler(handler) }
        for item in observers { NSWorkspace.shared.notificationCenter.removeObserver(item) }
    }
}

private func onMain<T>(_ block: () -> T) -> T {
    Thread.isMainThread ? block() : DispatchQueue.main.sync(execute: block)
}

@_cdecl("skydivelight_controls")
public func controls(_ marker: Int64, _ manual: Int32, _ mask: UnsafeMutablePointer<Int32>,
                     _ notify: @escaping Notify) -> UnsafeMutableRawPointer? {
    onMain {
        let c = Controls(marker, notify)
        guard c.start(manual != 0) else { c.stop(); return nil }
        mask.pointee = c.mask
        return Unmanaged.passRetained(c).toOpaque()
    }
}

@_cdecl("skydivelight_unregister")
public func unregister(_ handle: UnsafeMutableRawPointer) {
    onMain { Unmanaged<Controls>.fromOpaque(handle).takeRetainedValue().stop() }
}
