// Draws the app icon: a white caption bubble on a blue rounded tile.
// Run from the repository root: `swift packaging/icon.swift`
// It writes packaging/icons/, the sizes cargo-packager turns into the .icns
// (macOS) and .ico (Windows) icons; "@2x" marks the 1024 px retina image. Drawn by hand rather than from SF Symbols, whose
// licence does not allow them in app icons.

import AppKit

let side: CGFloat = 1024
let image = NSImage(size: NSSize(width: side, height: side), flipped: false) { rect in
    // Apple's icon grid: an 824 pt tile centred in 1024.
    let tile = rect.insetBy(dx: 100, dy: 100)
    let tilePath = NSBezierPath(roundedRect: tile, xRadius: 185, yRadius: 185)
    let top = NSColor(calibratedRed: 0.22, green: 0.47, blue: 0.93, alpha: 1)
    let bottom = NSColor(calibratedRed: 0.07, green: 0.15, blue: 0.42, alpha: 1)
    NSGradient(starting: top, ending: bottom)!.draw(in: tilePath, angle: -90)

    // The bubble, with a tail at its lower left.
    let bubble = NSRect(x: 240, y: 380, width: 544, height: 380)
    let bubblePath = NSBezierPath(roundedRect: bubble, xRadius: 90, yRadius: 90)
    let tail = NSBezierPath()
    tail.move(to: NSPoint(x: 330, y: 400))
    tail.line(to: NSPoint(x: 300, y: 270))
    tail.line(to: NSPoint(x: 450, y: 390))
    tail.close()
    NSColor.white.setFill()
    bubblePath.fill()
    tail.fill()

    // Two lines of "caption" text.
    let ink = NSColor(calibratedRed: 0.13, green: 0.30, blue: 0.72, alpha: 1)
    ink.setFill()
    NSBezierPath(roundedRect: NSRect(x: 320, y: 600, width: 384, height: 56), xRadius: 28, yRadius: 28).fill()
    NSBezierPath(roundedRect: NSRect(x: 320, y: 490, width: 260, height: 56), xRadius: 28, yRadius: 28).fill()
    return true
}

func write(_ pixels: Int, _ name: String) {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                               bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                               colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSGraphicsContext.current!.imageInterpolation = .high
    image.draw(in: NSRect(x: 0, y: 0, width: pixels, height: pixels))
    NSGraphicsContext.restoreGraphicsState()
    try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "packaging/icons/\(name).png"))
}

try! FileManager.default.createDirectory(atPath: "packaging/icons", withIntermediateDirectories: true)
for size in [32, 64, 128, 256, 512] {
    write(size, "\(size)x\(size)")
}
write(1024, "512x512@2x")
print("wrote packaging/icons")
