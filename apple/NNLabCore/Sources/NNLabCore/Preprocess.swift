// Inputs and preprocessing, bit-identical to nnlab.inference.inputs:
//   flatten   (N, d1, d2, ...) -> (N, d1*d2*...)
//   to_float  cast, then multiply by Float(scale) in the target precision
//   normalize (x - T(mean)) / T(std) in the input's precision

import Foundation

/// A dense array with a leading batch dimension, stored as little-endian bytes.
public struct InputArray: Sendable {
    public var shape: [Int]
    public var dtype: DType
    public var data: Data

    public init(shape: [Int], dtype: DType, data: Data) throws {
        guard shape.count >= 2, shape.reduce(1, *) * dtype.size == data.count else {
            throw TraceError("input of \(data.count) bytes does not match shape \(shape) \(dtype)")
        }
        self.shape = shape; self.dtype = dtype; self.data = data
    }

    /// N grayscale images (row-major pixels 0...255).
    public static func images(_ pixels: [UInt8], count: Int, height: Int, width: Int) throws -> InputArray {
        try InputArray(shape: [count, height, width], dtype: .uint8, data: Data(pixels))
    }

    public static func floats(_ values: [Float], shape: [Int]) throws -> InputArray {
        try InputArray(shape: shape, dtype: .float32, data: floatData(values))
    }
}

func floatData(_ values: [Float]) -> Data {
    var data = Data(capacity: values.count * 4)
    for v in values { withUnsafeBytes(of: v.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
    return data
}

func doubleData(_ values: [Double]) -> Data {
    var data = Data(capacity: values.count * 8)
    for v in values { withUnsafeBytes(of: v.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
    return data
}

func int64Data(_ values: [Int64]) -> Data {
    var data = Data(capacity: values.count * 8)
    for v in values { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    return data
}

public enum PreprocessStep: Sendable, Equatable {
    case flatten
    case toFloat(dtype: DType, scale: Double)
    case normalize(mean: Double, std: Double)

    public init(json: JSONValue) throws {
        let params = json["params"]?.objectValue ?? [:]
        switch json["name"]?.stringValue {
        case "flatten":
            guard params.isEmpty else { throw TraceError("flatten takes no parameters") }
            self = .flatten
        case "to_float":
            guard let name = params["dtype"]?.stringValue, let dtype = DType(rawValue: name),
                  dtype == .float32 || dtype == .float64,
                  let scale = params["scale"]?.doubleValue, scale.isFinite, scale > 0, params.count == 2
            else { throw TraceError("invalid to_float parameters") }
            self = .toFloat(dtype: dtype, scale: scale)
        case "normalize":
            guard let mean = params["mean"]?.doubleValue, let std = params["std"]?.doubleValue,
                  mean.isFinite, std.isFinite, std > 0, params.count == 2
            else { throw TraceError("invalid normalize parameters") }
            self = .normalize(mean: mean, std: std)
        default:
            throw TraceError("unknown preprocessing step \(json["name"]?.stringValue ?? "?")")
        }
    }

    public var name: String {
        switch self {
        case .flatten: "flatten"
        case .toFloat: "to_float"
        case .normalize: "normalize"
        }
    }

    /// {"name", "params"} as recorded in a trace's input section.
    public var json: JSONValue {
        let params: [String: JSONValue]
        switch self {
        case .flatten: params = [:]
        case let .toFloat(dtype, scale): params = ["dtype": .string(dtype.rawValue), "scale": .double(scale)]
        case let .normalize(mean, std): params = ["mean": .double(mean), "std": .double(std)]
        }
        return .object(["name": .string(name), "params": .object(params)])
    }

    public func apply(_ x: InputArray) throws -> InputArray {
        switch self {
        case .flatten:
            return try InputArray(shape: [x.shape[0], x.shape.dropFirst().reduce(1, *)], dtype: x.dtype, data: x.data)
        case let .toFloat(dtype, scale):
            let values = doubles(data: x.data, dtype: x.dtype)
            if dtype == .float32 {
                let s = Float(scale)
                return try InputArray(shape: x.shape, dtype: .float32, data: floatData(values.map { Float($0) * s }))
            }
            return try InputArray(shape: x.shape, dtype: .float64, data: doubleData(values.map { $0 * scale }))
        case let .normalize(mean, std):
            switch x.dtype {
            case .float32:
                let m = Float(mean), s = Float(std)
                return try InputArray(shape: x.shape, dtype: .float32,
                                      data: floatData(doubles(data: x.data, dtype: .float32).map { (Float($0) - m) / s }))
            case .float64:
                return try InputArray(shape: x.shape, dtype: .float64,
                                      data: doubleData(doubles(data: x.data, dtype: .float64).map { ($0 - mean) / std }))
            default:
                throw TraceError("normalize needs a floating-point input; add to_float first")
            }
        }
    }
}
