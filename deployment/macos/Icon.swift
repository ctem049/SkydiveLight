import AppKit

// Render vector paths at every required icon size.
let folder = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let n = size * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: n, pixelsHigh: n,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        let context = NSGraphicsContext(bitmapImageRep: bitmap)!
        NSGraphicsContext.current = context
        let factor = CGFloat(n) / 100
        context.cgContext.scaleBy(x: factor, y: factor)
        let tile = NSBezierPath(roundedRect: NSRect(x: 7, y: 7, width: 86, height: 86),
                                xRadius: 20, yRadius: 20)
        NSGradient(starting: NSColor(srgbRed: 0.15, green: 0.31, blue: 0.86, alpha: 1),
                   ending: NSColor(srgbRed: 0.06, green: 0.72, blue: 0.73, alpha: 1))!.draw(in: tile, angle: 67)
        let plume = NSBezierPath()
        plume.move(to: NSPoint(x: 28, y: 35))
        plume.curve(to: NSPoint(x: 77, y: 78), controlPoint1: NSPoint(x: 26, y: 61),
                    controlPoint2: NSPoint(x: 48, y: 79))
        plume.curve(to: NSPoint(x: 70, y: 51), controlPoint1: NSPoint(x: 78, y: 67),
                    controlPoint2: NSPoint(x: 74, y: 57))
        for (x, y) in [(53,46),(66,46),(55,36),(42,33),(50,32),(32,29),(62,66)] {
            plume.line(to: NSPoint(x: x, y: y))
        }
        plume.close()
        NSColor.white.set()
        plume.fill()
        let stem = NSBezierPath()
        stem.move(to: NSPoint(x: 24,y: 23))
        stem.line(to: NSPoint(x: 36,y: 39))
        stem.lineWidth = 3
        stem.lineCapStyle = .round
        stem.stroke()
        NSGraphicsContext.current = nil
        let file = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(file))
    }
}
