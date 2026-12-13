import Foundation
import Testing
@testable import NNLabCore

/// An ellipse like a handwritten zero, on a 300x300 canvas.
func zeroStroke(cx: Double = 150, cy: Double = 150, rx: Double = 50, ry: Double = 90) -> [[Point2D]] {
    [(0...64).map { i in
        let t = Double(i) / 64 * 2 * .pi
        return Point2D(x: cx + rx * cos(t), y: cy + ry * sin(t))
    }]
}

@Test func drawingsAreScaledAndCentredLikeMNIST() throws {
    let r = DigitRasterizer()
    let image = try #require(r.rasterize(zeroStroke(), canvas: (300, 300)))
    #expect(image.count == 784)
    let com = try #require(centerOfMass(image, side: 28))
    #expect(abs(com.x - 14) <= 0.5 && abs(com.y - 14) <= 0.5)
    // The longer side (height) spans about 20 pixels, stroke included, as in MNIST.
    let rows = (0..<28).filter { row in (0..<28).contains { image[row * 28 + $0] > 0 } }
    #expect((19...21).contains(rows.count))
    // Ink coverage in the range of MNIST digits (on average ~19% of pixels are non-zero).
    let inked = image.filter { $0 > 0 }.count
    #expect((90...260).contains(inked), "inked \(inked)")
}

@Test func positionAndSizeOnTheCanvasDoNotMatter() throws {
    let r = DigitRasterizer()
    let a = try #require(r.rasterize(zeroStroke(), canvas: (300, 300)))
    let b = try #require(r.rasterize(zeroStroke(cx: 60, cy: 220, rx: 25, ry: 45), canvas: (300, 300)))
    let differing = zip(a, b).filter { abs(Int($0) - Int($1)) > 40 }.count
    #expect(differing < 40, "differing \(differing)")
}

@Test func emptyAndDotDrawings() throws {
    let r = DigitRasterizer()
    #expect(r.rasterize([], canvas: (300, 300)) == nil)
    #expect(r.rasterize([[]], canvas: (300, 300)) == nil)
    let dot = try #require(r.rasterize([[Point2D(x: 10, y: 10)]], canvas: (300, 300)))
    #expect(dot.filter { $0 > 0 }.count < 30)
    let source = r.source(strokes: zeroStroke(), canvas: (300, 300))
    #expect(source["kind"] == .string("drawing") && source["centering"] == .string("mnist-com-v1"))
    #expect(source["points"] == .int(65))
}
