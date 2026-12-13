import CoreGraphics
import NNLabCore
import SwiftUI

/// A 2-D view of tensor values as a grayscale image: `lo` maps to black and `hi` to
/// white. The values are the trace's own; only the colour scale is chosen here.
struct TensorImage: View {
    let values: [Double]
    let rows: Int
    let columns: Int
    let lo: Double
    let hi: Double

    var body: some View {
        if let image = Self.cgImage(values: values, rows: rows, columns: columns, lo: lo, hi: hi) {
            Image(decorative: image, scale: 1)
                .interpolation(.none)
                .resizable()
                .aspectRatio(CGFloat(columns) / CGFloat(rows), contentMode: .fit)
        } else {
            Rectangle().fill(.quaternary)
        }
    }

    static func cgImage(values: [Double], rows: Int, columns: Int, lo: Double, hi: Double) -> CGImage? {
        guard rows * columns == values.count, rows > 0 else { return nil }
        let span = hi > lo ? hi - lo : 1
        var bytes = values.map { UInt8(max(0, min(255, (($0 - lo) / span * 255).rounded()))) }
        return bytes.withUnsafeMutableBytes { buffer in
            CGContext(data: buffer.baseAddress, width: columns, height: rows, bitsPerComponent: 8, bytesPerRow: columns,
                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)?.makeImage()
        }
    }
}

/// One stage of the input pipeline as a 28x28 image with its value range.
struct StageImage: View {
    let title: String
    let subtitle: String
    let tensor: Tensor
    let row: Int

    var body: some View {
        let width = tensor.shape?.dropFirst().reduce(1, *) ?? 0
        let all = tensor.doubles()
        let values = Array(all[(row * width)..<min((row + 1) * width, all.count)])
        let side = Int(Double(width).squareRoot())
        let lo = values.min() ?? 0, hi = values.max() ?? 1
        VStack(spacing: 4) {
            TensorImage(values: values, rows: side, columns: side, lo: lo, hi: hi)
                .frame(width: 96, height: 96)
                .clipShape(RoundedRectangle(cornerRadius: 4))
                .overlay(RoundedRectangle(cornerRadius: 4).stroke(.separator))
            Text(verbatim: title).font(.caption.monospaced().bold())
            Text(verbatim: subtitle).font(.caption2).foregroundStyle(.secondary)
            Text(verbatim: "[\(lo.formatted(.number.precision(.significantDigits(3)))), \(hi.formatted(.number.precision(.significantDigits(3))))]")
                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
        }
        .help(Text(verbatim: "\(tensor.id): \(tensor.dtype?.rawValue ?? "?") \(tensor.shape ?? []) · \(tensor.availability.rawValue)"))
    }
}
