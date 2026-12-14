import Foundation

/// Derived values: computed after a run from observed values and parameters, never
/// shown as model outputs. Equal to `nnlab.inference.derived` in Python:
///
///     contribution[i] = a(l-1)[sample, i] · Wl[i, j]   (in the trace's dtype, float32 for float16/32)
///     residual = Σ contribution (float64, NumPy pairwise) + bl[j] − z_l[sample, j]
///
/// The residual shows how exactly the decomposition reproduces the observed
/// pre-activation; it is non-zero only through rounding.
public struct Contributions: Sendable, Equatable {
    public let layer: Int
    public let neuron: Int
    public let sample: Int
    /// One value per input of the layer, in input order.
    public let values: [Double]
    public let bias: Double
    public let observed: Double
    public let residual: Double

    public var id: String { "contrib.L\(layer).n\(neuron).s\(sample)" }
    public var formula: String { "a\(layer - 1)[\(sample), i] * W\(layer)[i, \(neuron)]" }
    public var sources: [String] { ["a\(layer - 1)", "W\(layer)"] }

    /// Input indices ordered by |contribution|, largest first; ties by index.
    public func ranked() -> [Int] {
        values.indices.sorted { a, b in
            let x = abs(values[a]), y = abs(values[b])
            return x != y ? x > y : a < b
        }
    }
}

public enum DerivedError: Error, CustomStringConvertible {
    case modelMismatch
    case outOfRange(String)
    case missing(String)

    public var description: String {
        switch self {
        case .modelMismatch: return "the trace was not made with this model"
        case let .outOfRange(what): return what
        case let .missing(id): return "the trace has no observed tensor \(id)"
        }
    }
}

/// Per-input contributions to pre-activation z_layer[neuron] of one sample.
/// `params` holds W1..WL (in_out layout, C order) and b1..bL as float32, as in an export.
public func neuronContributions(trace: InferenceTrace, modelId: String, layerSizes: [Int],
                                params: [String: [Float]], layer: Int, neuron: Int,
                                sample: Int = 0) throws -> Contributions {
    guard trace.model["model_id"]?.stringValue == modelId else { throw DerivedError.modelMismatch }
    let numLayers = layerSizes.count - 1
    guard (1...max(numLayers, 1)).contains(layer), numLayers >= 1 else {
        throw DerivedError.outOfRange("layer must be in 1..\(numLayers), got \(layer)")
    }
    let fanIn = layerSizes[layer - 1], width = layerSizes[layer]
    guard (0..<width).contains(neuron) else {
        throw DerivedError.outOfRange("neuron must be in [0, \(width)), got \(neuron)")
    }
    guard let inputs = trace.tensors["a\(layer - 1)"], inputs.availability == .observed,
          let inputType = inputs.dtype else { throw DerivedError.missing("a\(layer - 1)") }
    guard let z = trace.tensors["z\(layer)"], z.availability == .observed else {
        throw DerivedError.missing("z\(layer)")
    }
    let rows = inputs.shape?.first ?? 0
    guard (0..<rows).contains(sample) else {
        throw DerivedError.outOfRange("sample must be in [0, \(rows)), got \(sample)")
    }
    guard let w = params["W\(layer)"], w.count == fanIn * width,
          let b = params["b\(layer)"], b.count == width else {
        throw DerivedError.missing("W\(layer)/b\(layer)")
    }
    let a = inputs.doubles(), zs = z.doubles()
    guard a.count == rows * fanIn, zs.count == rows * width else {
        throw DerivedError.outOfRange("a\(layer - 1) or z\(layer) does not match the layer sizes")
    }
    // NumPy promotes float16/float32 × float32 to float32 and float64 × float32 to float64.
    let wide = inputType == .float64
    var values = [Double](repeating: 0, count: fanIn)
    for i in 0..<fanIn {
        let x = a[sample * fanIn + i], weight = w[i * width + neuron]
        values[i] = wide ? x * Double(weight) : Double(Float(x) * weight)
    }
    let bias = Double(b[neuron])
    let observed = zs[sample * width + neuron]
    let sum = values.withUnsafeBufferPointer { numpyPairwiseSum($0) }
    return Contributions(layer: layer, neuron: neuron, sample: sample, values: values, bias: bias,
                         observed: observed, residual: sum + bias - observed)
}

/// One layer's observed pre-activations and activations for one sample, for display.
public struct LayerValues: Sendable {
    public let layer: Int
    public let z: [Double]
    /// The activation after the layer: a_l, or the probabilities for the output layer
    /// when the trace has no a_L (the output layer has no ReLU).
    public let a: [Double]?
}

/// z_l and a_l rows of one sample for l = 1...L, read from the trace as recorded.
public func layerValues(trace: InferenceTrace, numLayers: Int, sample: Int) -> [LayerValues] {
    func row(_ id: String) -> [Double]? {
        guard let t = trace.tensors[id], t.availability == .observed, let shape = t.shape, shape.count == 2,
              (0..<shape[0]).contains(sample) else { return nil }
        let all = t.doubles()
        return Array(all[(sample * shape[1])..<((sample + 1) * shape[1])])
    }
    return (1...max(numLayers, 1)).compactMap { l in
        guard let z = row("z\(l)") else { return nil }
        return LayerValues(layer: l, z: z, a: row("a\(l)"))
    }
}
