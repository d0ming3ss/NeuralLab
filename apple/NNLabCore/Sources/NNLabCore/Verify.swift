import Foundation

/// One stage check of `verifyTrace`, as `nnlab.inference.verify.Check`.
public struct StageCheck: Sendable, Equatable {
    public let stage: String
    /// nil: not checked (a value was unavailable).
    public let passed: Bool?
    public let maxError: Double?
    public let bound: Double?
    public let note: String

    public init(_ stage: String, _ passed: Bool?, _ maxError: Double? = nil, _ bound: Double? = nil, note: String = "") {
        self.stage = stage
        self.passed = passed
        self.maxError = maxError
        self.bound = bound
        self.note = note
    }

    /// max error / bound, the fraction of the rounding bound the stage used.
    public var ratio: Double? {
        guard let maxError, let bound, bound > 0 else { return nil }
        return maxError / bound
    }

    public var json: JSONValue {
        func number(_ v: Double?) -> JSONValue { v.map { .double($0) } ?? .null }
        return .object(["stage": .string(stage), "passed": passed.map { .bool($0) } ?? .null,
                        "max_error": number(maxError), "bound": number(bound), "note": .string(note)])
    }
}

/// The verification of a trace against its model: Swift port of
/// `nnlab.inference.verify.verify_trace`. Every stage is recomputed in float64 from the
/// trace's own observed inputs and the parameters and checked against the same rounding
/// bounds. Matrix products sum in a different order than NumPy's BLAS, so errors and
/// bounds agree with Python to about 1e-12 relative, not bit for bit; pass/fail agree.
public func verifyTrace(_ trace: InferenceTrace, modelId: String, layerSizes: [Int],
                        params: [String: [Float]]) throws -> [StageCheck] {
    guard trace.model["model_id"]?.stringValue == modelId else { throw DerivedError.modelMismatch }
    let precision = trace.backend["precision"]?.stringValue ?? ""
    guard let u = unitRoundoff(precision) else { throw TraceError("unknown backend precision \(precision)") }
    var checks: [StageCheck] = []

    func observed(_ id: String) -> (values: [Double], shape: [Int], dtype: DType)? {
        guard let t = trace.tensors[id], t.availability.hasData, let shape = t.shape, let dtype = t.dtype else { return nil }
        return (t.doubles(), shape, dtype)
    }

    if let stage = trace.stages.first(where: { $0.kind == "model_input" }) {
        if let source = stage.inputs.first.flatMap(observed), let a0 = observed("a0") {
            checks.append(checkModelInput(source: source, a0: a0, precision: precision))
        } else {
            checks.append(StageCheck("model.input", nil, note: "input or a0 unavailable"))
        }
    }

    let last = layerSizes.count - 1
    var logits: (values: [Double], shape: [Int], dtype: DType)?
    for layer in 1...max(last, 1) {
        guard trace.tensors["z\(layer)"] != nil else { continue }
        let a = observed("a\(layer - 1)"), z = observed("z\(layer)")
        if layer == last { logits = z }
        if let a, let z, let w = params["W\(layer)"], let b = params["b\(layer)"] {
            let fanIn = layerSizes[layer - 1], width = layerSizes[layer]
            let rows = a.shape.first ?? 0
            let shapeOK = a.shape == [rows, fanIn] && z.shape == [rows, width]
            if !shapeOK {
                checks.append(StageCheck("L\(layer).linear", false, note: "shapes do not match the layer"))
            } else {
                let k = Double(fanIn + 2)
                let gamma = k * u / (1 - k * u)
                var maxError = 0.0, maxBound = 0.0, ok = true
                for r in 0..<rows {
                    for j in 0..<width {
                        var exact = 0.0, scale = 0.0
                        for i in 0..<fanIn {
                            let x = a.values[r * fanIn + i], weight = Double(w[i * width + j])
                            exact += x * weight
                            scale += abs(x) * abs(weight)
                        }
                        exact += Double(b[j])
                        scale += abs(Double(b[j]))
                        let bound = gamma * scale + 1e-30
                        let error = abs(z.values[r * width + j] - exact)
                        if !(error <= bound) { ok = false }
                        maxError = max(maxError, error)
                        maxBound = max(maxBound, bound)
                    }
                }
                checks.append(StageCheck("L\(layer).linear", ok, maxError, maxBound))
            }
        } else {
            checks.append(StageCheck("L\(layer).linear", nil, note: "input or output unavailable"))
        }
        if layer < last, trace.tensors["a\(layer)"] != nil {
            if let z, let out = observed("a\(layer)") {
                if out.shape == z.shape {
                    var ok = true, maxError = 0.0
                    for (o, x) in zip(out.values, z.values) {
                        let expected = max(x, 0)
                        if o != expected { ok = false }
                        maxError = max(maxError, abs(o - expected))
                    }
                    checks.append(StageCheck("L\(layer).relu", ok, maxError))
                } else {
                    checks.append(StageCheck("L\(layer).relu", false))
                }
            } else {
                checks.append(StageCheck("L\(layer).relu", nil, note: "input or output unavailable"))
            }
        }
    }

    if trace.tensors["probabilities"] != nil {
        if let logits, let p = observed("probabilities"), p.shape == logits.shape, logits.shape.count == 2 {
            let rows = logits.shape[0], width = logits.shape[1]
            var error = 0.0, rowError = 0.0
            for r in 0..<rows {
                let z = Array(logits.values[(r * width)..<((r + 1) * width)])
                let top = z.max() ?? 0
                let e = z.map { Foundation.exp($0 - top) }
                let total = e.withUnsafeBufferPointer { numpyPairwiseSum($0) }
                var rowSum = [Double]()
                for j in 0..<width {
                    let observedP = p.values[r * width + j]
                    error = max(error, abs(observedP - e[j] / total))
                    rowSum.append(observedP)
                }
                rowError = max(rowError, abs(rowSum.withUnsafeBufferPointer { numpyPairwiseSum($0) } - 1))
            }
            let bound = 32 * u, rowBound = Double(width) * 4 * u
            checks.append(StageCheck("post.softmax", error <= bound && rowError <= rowBound, error, bound,
                                     note: "row-sum error \(String(format: "%.3g", rowError)) (bound \(String(format: "%.3g", rowBound)))"))
        } else {
            checks.append(StageCheck("post.softmax", nil, note: "logits or probabilities unavailable"))
        }
    }
    if trace.tensors["prediction"] != nil {
        if let logits, logits.shape.count == 2, let prediction = observed("prediction"), let ranking = observed("ranking") {
            let rows = logits.shape[0], width = logits.shape[1]
            var ok = prediction.values.count == rows && ranking.values.count == rows * width
            for r in 0..<rows where ok {
                let z = Array(logits.values[(r * width)..<((r + 1) * width)])
                let order = z.indices.sorted { z[$0] != z[$1] ? z[$0] > z[$1] : $0 < $1 }
                let first = z.indices.first { z[$0] == z.max() } ?? -1
                ok = Int(prediction.values[r]) == first
                    && ranking.values[(r * width)..<((r + 1) * width)].map { Int($0) } == order
            }
            checks.append(StageCheck("post.argmax", ok))
        } else {
            checks.append(StageCheck("post.argmax", nil, note: "a value is unavailable"))
        }
    }
    return checks
}

/// Unit roundoff of a backend precision: eps / 2.
public func unitRoundoff(_ precision: String) -> Double? {
    switch precision {
    case "float16": return 0x1p-11
    case "float32": return 0x1p-24
    case "float64": return 0x1p-53
    default: return nil
    }
}

/// Float to IEEE 754 binary16 bits, rounding to nearest, ties to even (as NumPy's astype).
public func floatToHalf(_ value: Float) -> UInt16 {
    let bits = value.bitPattern
    let sign = UInt16((bits >> 16) & 0x8000)
    let exponent = Int((bits >> 23) & 0xFF)
    var mantissa = bits & 0x7F_FFFF
    if exponent == 0xFF { return sign | 0x7C00 | (mantissa != 0 ? 0x200 : 0) }
    let e = exponent - 127 + 15
    if e >= 31 { return sign | 0x7C00 }
    if e <= 0 {
        // subnormal half (or zero): shift the full significand
        if e < -10 { return sign }
        mantissa |= 0x80_0000
        let shift = UInt32(14 - e)
        var half = mantissa >> shift
        let rest = mantissa & ((1 << shift) - 1), halfway = UInt32(1) << (shift - 1)
        if rest > halfway || (rest == halfway && half & 1 == 1) { half += 1 }
        return sign | UInt16(half)
    }
    var half = UInt32(e) << 10 | (mantissa >> 13)
    let rest = mantissa & 0x1FFF
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) { half += 1 }   // may carry into the exponent: correct
    return sign | UInt16(half)
}

/// A value cast to a precision and back, as NumPy's astype round trip.
func cast(_ x: Double, to precision: String) -> Double {
    switch precision {
    case "float16": return Double(halfToFloat(floatToHalf(Float(x))))
    case "float32": return Double(Float(x))
    default: return x
    }
}

/// np.spacing(|v|) of a value representable in the precision.
func spacing(_ v: Double, precision: String) -> Double {
    switch precision {
    case "float16":
        let bits = floatToHalf(Float(abs(v)))
        return Double(halfToFloat(bits + 1)) - Double(halfToFloat(bits))
    case "float32":
        let f = Float(abs(v))
        return Double(f.nextUp) - Double(f)
    default:
        return abs(v).nextUp - abs(v)
    }
}

private func dtypeSize(_ dtype: DType) -> Int { dtype.size }

func checkModelInput(source: (values: [Double], shape: [Int], dtype: DType),
                     a0: (values: [Double], shape: [Int], dtype: DType), precision: String) -> StageCheck {
    guard source.shape == a0.shape else {
        return StageCheck("model.input", false, note: "a0 has shape \(a0.shape), input \(source.shape)")
    }
    // the cast to the precision, then to a0's dtype (both exact for the dtypes involved)
    let a0Precision = a0.dtype.rawValue
    if zip(source.values, a0.values).allSatisfy({ cast(cast($0, to: precision), to: a0Precision) == $1 }) {
        return StageCheck("model.input", true)
    }
    let floating: Set<DType> = [.float16, .float32, .float64]
    let precisionSize = ["float16": 2, "float32": 4, "float64": 8][precision] ?? 8
    guard floating.contains(source.dtype), precisionSize < dtypeSize(source.dtype) else {
        return StageCheck("model.input", false, note: "a0 differs from the preprocessed input")
    }
    let representable = a0.values.allSatisfy { cast($0, to: precision) == $0 }
    var maxError = 0.0, maxHalf = 0.0, within = true
    for (x, y) in zip(source.values, a0.values) {
        let half = spacing(cast(x, to: precision), precision: precision) / 2
        let error = abs(y - x)
        if !(error <= half) { within = false }
        maxError = max(maxError, error)
        maxHalf = max(maxHalf, half)
    }
    let ok = representable && within
    return StageCheck("model.input", ok, maxError, maxHalf,
                      note: ok ? "correctly rounded; exact ties rounded differently from NumPy"
                               : "a0 is not the input rounded to the backend precision")
}

/// The difference of one tensor between two traces of the same input.
public struct TensorDifference: Sendable, Identifiable {
    public var id: String { tensor }
    public let tensor: String
    public let maxAbs: Double
    /// Index of the largest difference (C order).
    public let at: Int
    public let count: Int
}

/// Elementwise differences of the tensors both traces observed, for the given sample
/// rows (traces of the same input can come from batches of different sizes).
public func compareTraces(_ a: InferenceTrace, rowA: Int, _ b: InferenceTrace, rowB: Int,
                          tensors: [String]) -> [TensorDifference] {
    func row(_ trace: InferenceTrace, _ id: String, _ r: Int) -> [Double]? {
        guard let t = trace.tensors[id], t.availability.hasData, let shape = t.shape, shape.count >= 1,
              (0..<shape[0]).contains(r) else { return nil }
        let width = shape.dropFirst().reduce(1, *)
        let all = t.doubles()
        return Array(all[(r * width)..<((r + 1) * width)])
    }
    return tensors.compactMap { id in
        guard let x = row(a, id, rowA), let y = row(b, id, rowB), x.count == y.count else { return nil }
        var worst = 0.0, at = 0
        for k in x.indices where abs(x[k] - y[k]) > worst { worst = abs(x[k] - y[k]); at = k }
        return TensorDifference(tensor: id, maxAbs: worst, at: at, count: x.count)
    }
}
