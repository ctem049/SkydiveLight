import AVFoundation
import ScreenCaptureKit
import AppKit

// Workers retain one opaque handle per stream. Never call back into Python from
// a media queue, or hold the media lock while waiting on the WindowServer.
private class Source: NSObject {
    let lock = NSLock()
    var closed = false
    var failure: Int64 = 0
    func close() { lock.withLock { closed = true } }
    func fail(_ code: Int64 = -1) {
        lock.withLock { if failure == 0 { failure = code } }
    }
    func read(_ dst: UnsafeMutableRawPointer, _ capacity: Int, _ timestamp: inout UInt64) -> Int64 { -1 }
}

// ScreenCaptureKit and AVCapture normally report host-clock PTS. A device
// can have a separate clock, in which case keep the callback's time estimate.
private func sampleTime(_ sample: CMSampleBuffer, now: UInt64) -> UInt64? {
    let pts = sample.presentationTimeStamp
    guard pts.isNumeric else { return nil }
    let value = CMTimeConvertScale(pts, timescale: 1_000_000_000, method: .roundTowardZero).value
    guard value > 0, UInt64(value) <= now, now - UInt64(value) < 5_000_000_000 else { return nil }
    return UInt64(value)
}

private final class Video: Source, SCStreamOutput, SCStreamDelegate {
    let queue = DispatchQueue(label: "skydivelight.screen")
    var stream: SCStream?
    var latest: CVPixelBuffer?
    var pts = CMTime.invalid
    var received: UInt64 = 0
    var idle: UInt64 = 0
    var refreshing = false
    var config: SCStreamConfiguration?
    var filter: SCContentFilter?

    func begin(_ id: UInt32, _ pid: Int32, _ width: Int, _ height: Int, _ fps: Int, _ cursor: Bool) async {
        do {
            let content: SCShareableContent
            if pid == getpid() {
                content = try await SCShareableContent.currentProcess
            } else {
                guard CGPreflightScreenCaptureAccess() else { return fail(-2) }
                content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            }
            let target: SCContentFilter
            if pid > 0 {
                guard let w = content.windows.first(where: {
                    $0.windowID == id && $0.owningApplication?.processID == pid && $0.isOnScreen
                }) else { return fail(-3) }
                target = SCContentFilter(desktopIndependentWindow: w)
            } else {
                guard let screen = content.displays.first(where: { $0.displayID == id })
                else { return fail(-3) }
                // A menu bar process without a visible window can be absent
                // from the on-screen applications. Never substitute another display.
                let own = getpid()
                var app = content.applications.first { $0.processID == own }
                if app == nil, let local = try? await SCShareableContent.currentProcess {
                    app = local.applications.first { $0.processID == own }
                }
                if let app {
                    target = SCContentFilter(display: screen, excludingApplications: [app], exceptingWindows: [])
                } else {
                    let windows = content.windows.filter { $0.owningApplication?.processID == own }
                    // An empty excludingWindows filter can stall startCapture
                    // for a process with no visible UI. Keep the same display.
                    target = windows.isEmpty
                        ? SCContentFilter(display: screen, excludingApplications: [], exceptingWindows: [])
                        : SCContentFilter(display: screen, excludingWindows: windows)
                }
            }
            let c = SCStreamConfiguration()
            c.width = width
            c.height = height
            c.scalesToFit = true
            c.preservesAspectRatio = true
            c.ignoreShadowsSingleWindow = true
            c.pixelFormat = kCVPixelFormatType_32BGRA
            c.minimumFrameInterval = CMTime(value: 1, timescale: Int32(fps))
            c.queueDepth = 3
            c.showsCursor = cursor
            c.capturesAudio = false
            let s = SCStream(filter: target, configuration: c, delegate: self)
            try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
            guard !lock.withLock({ closed }) else { return }
            try await s.startCapture()
            let stop = lock.withLock {
                if closed { return true }
                stream = s
                config = c
                filter = target
                return false
            }
            if stop { try? await s.stopCapture() }
        } catch { fail(-4) }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) { fail(-5) }
    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sample.isValid,
              let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                          as? [[SCStreamFrameInfo: Any]])?.first,
              let raw = info[.status] as? Int, let status = SCFrameStatus(rawValue: raw) else { return }
        switch status {
        case .complete: accept(sample)
        case .idle: lock.withLock { idle = DispatchTime.now().uptimeNanoseconds }
        case .blank, .suspended, .stopped: fail(-5)
        default: break
        }
    }

    func accept(_ sample: CMSampleBuffer) {
        guard sample.isValid, let image = sample.imageBuffer, sample.presentationTimeStamp.isNumeric else { return }
        lock.withLock {
            if closed || (pts.isValid && sample.presentationTimeStamp <= pts) { return }
            latest = image
            pts = sample.presentationTimeStamp
            let now = DispatchTime.now().uptimeNanoseconds
            received = sampleTime(sample, now: now) ?? now
        }
    }

    override func read(_ dst: UnsafeMutableRawPointer, _ capacity: Int, _ timestamp: inout UInt64) -> Int64 {
        lock.lock()
        if closed || failure != 0 {
            let code = closed ? -1 : failure
            lock.unlock()
            return code
        }
        let now = DispatchTime.now().uptimeNanoseconds
        if received != 0 && now - received > 750_000_000 && now - idle < 400_000_000,
           !refreshing, let f = filter, let c = config {
            refreshing = true
            // A static screen may produce only idle notifications. Require real pixels.
            SCScreenshotManager.captureSampleBuffer(contentFilter: f, configuration: c) { [weak self] sample, _ in
                if let sample { self?.accept(sample) }
                if let self { self.lock.withLock { self.refreshing = false } }
            }
        }
        guard let image = latest else { lock.unlock(); return 0 }
        latest = nil
        let stamp = received
        lock.unlock()
        let row = CVPixelBufferGetWidth(image) * 4
        let height = CVPixelBufferGetHeight(image)
        let stride = CVPixelBufferGetBytesPerRow(image)
        guard row * height == capacity, stride >= row else { return -6 }
        guard CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else { return -1 }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let bytes = CVPixelBufferGetBaseAddress(image) else { return -1 }
        for y in 0..<height { memcpy(dst + y * row, bytes + y * stride, row) }
        timestamp = stamp
        return 1
    }

    override func close() {
        super.close()
        let s = lock.withLock { () -> SCStream? in
            defer { stream = nil; latest = nil }
            return stream
        }
        s?.stopCapture { _ in }
    }
}

private final class Audio: Source, AVCaptureAudioDataOutputSampleBufferDelegate {
    let queue = DispatchQueue(label: "skydivelight.microphone")
    let session = AVCaptureSession()
    var blocks: [(Int64, UInt64, Data)] = []
    var pending = Data()
    var seq: Int64 = 0
    var device: AVCaptureDevice?

    func begin(_ uid: String) {
        guard !lock.withLock({ closed }),
              AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
              let mic = AVCaptureDevice(uniqueID: uid), mic.hasMediaType(.audio),
              let input = try? AVCaptureDeviceInput(device: mic), session.canAddInput(input)
        else { return fail() }
        device = mic
        session.addInput(input)
        let output = AVCaptureAudioDataOutput()
        output.audioSettings = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000,
                                AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
                                AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false]
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { return fail() }
        session.addOutput(output)
        if !lock.withLock({ closed }) { session.startRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let data = sample.dataBuffer, data.dataLength > 0, device?.isConnected == true,
              let format = sample.formatDescription?.audioStreamBasicDescription,
              format.mSampleRate == 48000, format.mBytesPerFrame == 2, format.mChannelsPerFrame == 1
        else { return fail() }
        var buf = Data(count: data.dataLength)
        let result = buf.withUnsafeMutableBytes { ptr in
            CMBlockBufferCopyDataBytes(data, atOffset: 0, dataLength: ptr.count, destination: ptr.baseAddress!)
        }
        guard result == noErr else { return fail() }
        let now = DispatchTime.now().uptimeNanoseconds
        let end = sampleTime(sample, now: now).map {
            min(now, $0 + UInt64(data.dataLength) * 1_000_000_000 / 96000)
        } ?? now
        lock.withLock {
            if closed { return }
            pending.append(buf)
            while pending.count >= 1920 {
                seq += 1
                let stamp = end - UInt64(pending.count) * 1_000_000_000 / 96000
                blocks.append((seq, stamp, pending.prefix(1920)))
                pending.removeFirst(1920)
                if blocks.count > 8 { blocks.removeFirst() }
            }
        }
    }

    override func read(_ dst: UnsafeMutableRawPointer, _ capacity: Int, _ timestamp: inout UInt64) -> Int64 {
        lock.withLock {
            if closed || failure != 0 || capacity != 1920 { return -1 }
            if blocks.isEmpty { return 0 }
            let (index, stamp, data) = blocks.removeFirst()
            data.copyBytes(to: dst.assumingMemoryBound(to: UInt8.self), count: 1920)
            timestamp = stamp
            return index
        }
    }

    override func close() {
        super.close()
        queue.async { self.session.stopRunning() }
    }
}

@_cdecl("skydivelight_video")
public func video(_ id: UInt32, _ pid: Int32, _ width: Int32, _ height: Int32,
                  _ fps: Int32, _ cursor: Int32) -> UnsafeMutableRawPointer {
    let v = Video()
    Task { await v.begin(id, pid, Int(width), Int(height), Int(fps), cursor != 0) }
    return Unmanaged<Source>.passRetained(v).toOpaque()
}

@_cdecl("skydivelight_display_uuid")
public func displayUUID(_ id: UInt32, _ dst: UnsafeMutablePointer<CChar>) -> Int32 {
    guard let uuid = CGDisplayCreateUUIDFromDisplayID(id)?.takeRetainedValue() else { return 0 }
    return CFStringGetCString(CFUUIDCreateString(nil, uuid), dst, 37, CFStringBuiltInEncodings.UTF8.rawValue) ? 1 : 0
}

@_cdecl("skydivelight_microphones")
public func microphones(_ emit: @convention(c) (UnsafePointer<CChar>, UnsafePointer<CChar>) -> Void) {
    for d in AVCaptureDevice.DiscoverySession(deviceTypes: [.microphone], mediaType: .audio, position: .unspecified).devices {
        emit(d.uniqueID, d.localizedName)
    }
}

@_cdecl("skydivelight_audio_permission")
public func permission(_ request: Int32) -> Int32 {
    let state = AVCaptureDevice.authorizationStatus(for: .audio)
    if request != 0 && state == .notDetermined { AVCaptureDevice.requestAccess(for: .audio) { _ in } }
    return state == .authorized ? 1 : 0
}

@_cdecl("skydivelight_audio_status")
public func audioStatus() -> Int32 {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .notDetermined: return 0
    case .restricted: return 1
    case .denied: return 2
    case .authorized: return 3
    @unknown default: return -1
    }
}

@_cdecl("skydivelight_audio")
public func audio(_ name: UnsafePointer<CChar>) -> UnsafeMutableRawPointer {
    let a = Audio(), uid = String(cString: name)
    a.queue.async { a.begin(uid) }
    return Unmanaged<Source>.passRetained(a).toOpaque()
}

@_cdecl("skydivelight_clock")
public func captureClock() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

@_cdecl("skydivelight_read_at")
public func readSource(_ handle: UnsafeMutableRawPointer, _ dst: UnsafeMutableRawPointer,
                       _ size: Int, _ timestamp: UnsafeMutablePointer<UInt64>) -> Int64 {
    Unmanaged<Source>.fromOpaque(handle).takeUnretainedValue().read(dst, size, &timestamp.pointee)
}

@_cdecl("skydivelight_close")
public func closeSource(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<Source>.fromOpaque(handle).takeRetainedValue().close()
}
