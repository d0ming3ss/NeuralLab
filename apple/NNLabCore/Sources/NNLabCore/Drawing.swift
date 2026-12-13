// Drawn digits to 28x28 uint8 images, the way MNIST digits were prepared (D31).
//
// Centering "mnist-com-v1":
// 1. the strokes' bounding box is scaled (aspect ratio kept) so its longer side is
//    20 pixels including the stroke width, and centred in the 28x28 field;
// 2. the strokes are drawn there, antialiased, white on black, with round caps and a
//    fixed width in target pixels;
// 3. the image is shifted by whole pixels so that its centre of mass (pixel centres at
//    i + 0.5) lies as close as possible to (14, 14).
// This builds the model's *input*; it is recorded in the trace's input.source, not as a
// preprocessing step. Very short drawings (a dot) are scaled as if 1/4 of the canvas.

import CoreGraphics
import Foundation

public struct Point2D: Sendable, Equatable {
    public var x: Double
    public var y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }
}

public struct DigitRasterizer: Sendable {
    public static let centering = "mnist-com-v1"
    public var side = 28
    public var box = 20.0
    public var strokeWidth = 2.6

    public init() {}

    /// The 28x28 image (row-major, 0...255) of the strokes, drawn on a canvas of the
    /// given size with y pointing down; nil if there is nothing drawn.
    public func rasterize(_ strokes: [[Point2D]], canvas: (width: Double, height: Double)) -> [UInt8]? {
        let points = strokes.flatMap { $0 }
        guard !points.isEmpty else { return nil }
        let minX = points.map(\.x).min()!, maxX = points.map(\.x).max()!
        let minY = points.map(\.y).min()!, maxY = points.map(\.y).max()!
        let extent = max(maxX - minX, maxY - minY, min(canvas.width, canvas.height) / 4)
        let scale = (box - strokeWidth) / extent
        let cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
        let half = Double(side) / 2

        var pixels = [UInt8](repeating: 0, count: side * side)
        let drawn: Bool = pixels.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: side, height: side, bitsPerComponent: 8,
                                          bytesPerRow: side, space: CGColorSpaceCreateDeviceGray(),
                                          bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            // CoreGraphics' origin is bottom-left; row 0 of the buffer is the top row.
            context.translateBy(x: 0, y: CGFloat(side))
            context.scaleBy(x: 1, y: -1)
            context.setShouldAntialias(true)
            context.setLineCap(.round)
            context.setLineJoin(.round)
            context.setLineWidth(strokeWidth)
            context.setStrokeColor(gray: 1, alpha: 1)
            context.setFillColor(gray: 1, alpha: 1)
            for stroke in strokes where !stroke.isEmpty {
                let mapped = stroke.map { CGPoint(x: ($0.x - cx) * scale + half, y: ($0.y - cy) * scale + half) }
                if mapped.count == 1 {
                    let r = strokeWidth / 2
                    context.fillEllipse(in: CGRect(x: mapped[0].x - r, y: mapped[0].y - r, width: 2 * r, height: 2 * r))
                } else {
                    context.addLines(between: mapped)
                    context.strokePath()
                }
            }
            return true
        }
        guard drawn else { return nil }
        return centerOfMassShift(pixels)
    }

    func centerOfMassShift(_ pixels: [UInt8]) -> [UInt8] {
        var total = 0.0, sx = 0.0, sy = 0.0
        for row in 0..<side {
            for col in 0..<side {
                let v = Double(pixels[row * side + col])
                total += v; sx += v * (Double(col) + 0.5); sy += v * (Double(row) + 0.5)
            }
        }
        guard total > 0 else { return pixels }
        let half = Double(side) / 2
        let dx = Int((half - sx / total).rounded()), dy = Int((half - sy / total).rounded())
        var shifted = [UInt8](repeating: 0, count: side * side)
        for row in 0..<side {
            for col in 0..<side {
                let r = row - dy, c = col - dx
                if r >= 0, r < side, c >= 0, c < side { shifted[row * side + col] = pixels[r * side + c] }
            }
        }
        return shifted
    }

    /// The trace's input.source for a drawing.
    public func source(strokes: [[Point2D]], canvas: (width: Double, height: Double)) -> [String: JSONValue] {
        [
            "kind": .string("drawing"),
            "centering": .string(Self.centering),
            "box": .double(box),
            "stroke_width": .double(strokeWidth),
            "canvas": .array([.double(canvas.width), .double(canvas.height)]),
            "strokes": .int(Int64(strokes.count)),
            "points": .int(Int64(strokes.reduce(0) { $0 + $1.count })),
        ]
    }
}

/// Centre of mass (x, y) of a square image, with pixel centres at i + 0.5.
public func centerOfMass(_ pixels: [UInt8], side: Int) -> (x: Double, y: Double)? {
    var total = 0.0, sx = 0.0, sy = 0.0
    for (i, v) in pixels.enumerated() where v > 0 {
        total += Double(v); sx += Double(v) * (Double(i % side) + 0.5); sy += Double(v) * (Double(i / side) + 0.5)
    }
    return total > 0 ? (sx / total, sy / total) : nil
}
