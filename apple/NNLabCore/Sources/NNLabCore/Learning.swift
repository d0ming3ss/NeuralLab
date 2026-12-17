// What the Learning view (Phase 4C) shows of a training-step trace, computed from
// the trace's own values. Everything here is derived and says so; nothing is put
// back into a trace.
//
// - StepTraceSummary: one bundle in a run's step_traces/ folder, read from its
//   step_trace.json only (the tensors are read when the trace is opened).
// - parameterStats: norms of a parameter's gradient, update and value per step.
// - neuronGradient: how each sample of the batch makes up the gradient of one neuron.
//   The contribution of sample s to dW_l[i, j] is A_(l−1)[s, i]·D_l[s, j], so the
//   contributions summed over the batch are A_(l−1)ᵀ·D_l, the observed dW_l: that sum
//   is checked against dW_l with the bound of the dW check (γ_(N+2)·|A|ᵀ·|D|).

import Foundation

public struct StepTraceSummary: Sendable, Identifiable, Hashable {
    public var id: String { traceId }
    public let directory: URL
    public let traceId: String
    public let created: String
    /// "init", "best" or "latest".
    public let source: String
    /// Epochs completed at the source checkpoint (nil for init).
    public let sourceEpoch: Int?
    public let steps: Int
    public let firstStep: Int
    public let lastStep: Int
    public let inRun: Bool

    public static func == (a: StepTraceSummary, b: StepTraceSummary) -> Bool { a.directory == b.directory }
    public func hash(into hasher: inout Hasher) { hasher.combine(directory) }

    /// A summary from step_trace.json, or nil when it is not a readable step trace.
    public static func read(_ directory: URL) -> StepTraceSummary? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent(StepTraceBundle.traceFile)),
              data.count <= StepTraceBundle.maxJSONBytes,
              let header = try? JSONParser.parse(data),
              header["format"]?.stringValue == stepTraceFormat, header["version"] == .int(stepTraceVersion),
              let traceId = header["trace_id"]?.stringValue,
              let kind = header["source"]?["kind"]?.stringValue,
              let steps = header["steps"]?.arrayValue, let first = steps.first?["global_step"]?.intValue,
              let last = steps.last?["global_step"]?.intValue,
              let inRun = header["in_run"]?.boolValue
        else { return nil }
        return StepTraceSummary(directory: directory, traceId: traceId, created: header["created"]?.stringValue ?? "",
                                source: kind, sourceEpoch: header["source"]?["epochs_completed"]?.intValue,
                                steps: steps.count, firstStep: first, lastStep: last, inRun: inRun)
    }

    /// The step traces of a run directory, newest first.
    public static func list(in run: URL) -> [StepTraceSummary] {
        let folder = run.appendingPathComponent(StepTraceBundle.directoryName)
        let entries = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return entries.filter { !$0.lastPathComponent.hasPrefix(".") }
            .compactMap(read)
            .sorted { ($0.created, $0.traceId) > ($1.created, $1.traceId) }
    }
}

// MARK: - per-parameter norms

public struct ParameterStats: Sendable, Identifiable {
    public var id: String { name }
    public let name: String
    public let layer: Int
    public let gradientNorm: Double
    public let updateNorm: Double
    public let weightNorm: Double

    /// ‖Δp‖ / ‖dp‖: how far the optimizer moved per unit of gradient (Adam rescales).
    public var stepPerGradient: Double? { gradientNorm > 0 ? updateNorm / gradientNorm : nil }
    /// ‖Δp‖ / ‖p‖ before the step: the relative size of the update.
    public var relativeUpdate: Double? { weightNorm > 0 ? updateNorm / weightNorm : nil }
}

private func l2(_ values: [Double]) -> Double { values.reduce(0) { $0 + $1 * $1 }.squareRoot() }

/// Norms of every parameter's gradient (dp), update (p.delta) and value (p.before).
public func parameterStats(_ trace: StepTrace, _ step: TrainingStep) -> [ParameterStats] {
    parameterNames(trace.numLayers).map { name in
        ParameterStats(name: name, layer: Int(name.dropFirst())!,
                       gradientNorm: l2(step.tensors["d\(name)"]!.doubles()),
                       updateNorm: l2(step.tensors["\(name).delta"]!.doubles()),
                       weightNorm: l2(step.tensors["\(name).before"]!.doubles()))
    }
}

/// The prediction of every sample of the batch: the first argmax of its logits ZL.
public func batchPredictions(_ trace: StepTrace, _ step: TrainingStep) -> [Int] {
    let z = step.tensors["Z\(trace.numLayers)"]!
    let classes = z.shape[1]
    let values = z.doubles()
    return (0..<step.size).map { r in
        var best = 0
        for c in 1..<classes where values[r * classes + c] > values[r * classes + best] { best = c }
        return best
    }
}

// MARK: - one neuron's gradient

public struct NeuronGradient: Sendable {
    public let layer: Int
    public let neuron: Int
    public let fanIn: Int
    /// D_l[s, j]: the neuron's error for each sample.
    public let errors: [Double]
    /// Column j of dW_l (observed), db_l[j] (observed).
    public let weightGradient: [Double]
    public let biasGradient: Double
    /// Contribution of each sample, A_(l−1)[s, :]·D_l[s, j] (derived), fanIn values each.
    public let contributions: [[Double]]
    /// Share of each sample along the observed gradient: ⟨c_s, dW[:, j]⟩ / ‖dW[:, j]‖²
    /// (derived; the shares sum to ⟨Σc_s, dW⟩ / ‖dW‖², which is 1 up to rounding).
    public let shares: [Double]
    /// Σ_s c_s against dW[:, j]: the check of the derivation.
    public let sumCheck: StageCheck

    /// Sample indices, the largest |share| first.
    public var ranking: [Int] {
        shares.indices.sorted { (abs(shares[$0]), -$0) > (abs(shares[$1]), -$1) }
    }
}

/// How the samples of `step` make up the gradient of neuron `neuron` of layer `layer`.
public func neuronGradient(_ trace: StepTrace, _ step: TrainingStep, layer: Int, neuron: Int) -> NeuronGradient {
    let a = step.tensors["A\(layer - 1)"]!, w = step.tensors["dW\(layer)"]!
    let d = layer == trace.numLayers ? step.tensors["dlogits"]! : step.tensors["D\(layer)"]!
    let n = step.size, fanIn = a.shape[1], width = d.shape[1]
    let aValues = a.doubles(), dValues = d.doubles(), dW = w.doubles()
    let errors = (0..<n).map { dValues[$0 * width + neuron] }
    let column = (0..<fanIn).map { dW[$0 * width + neuron] }
    var contributions: [[Double]] = []
    var sum = [Double](repeating: 0, count: fanIn), scale = sum
    for s in 0..<n {
        let row = (0..<fanIn).map { aValues[s * fanIn + $0] * errors[s] }
        for i in 0..<fanIn {
            sum[i] += row[i]
            scale[i] += abs(row[i])
        }
        contributions.append(row)
    }
    let u = trace.dtype == .float32 ? Double(Float.ulpOfOne) / 2 : Double.ulpOfOne / 2
    let k = Double(n + 2), gamma = k * u / (1 - k * u)
    var maxError = 0.0, maxBound = 0.0, ok = true
    for i in 0..<fanIn {
        let error = abs(column[i] - sum[i]), bound = gamma * scale[i] + 1e-30
        if !(error <= bound) { ok = false }
        maxError = max(maxError, error)
        maxBound = max(maxBound, bound)
    }
    let check = StageCheck("L\(layer).neuron\(neuron).contributions", ok, maxError, maxBound,
                           note: "Σ_s A[s, :]·D[s, j] against the observed dW[:, j]")
    let norm2 = column.reduce(0) { $0 + $1 * $1 }
    let shares = contributions.map { c in
        norm2 > 0 ? zip(c, column).reduce(0) { $0 + $1.0 * $1.1 } / norm2 : 0
    }
    let bias = step.tensors["db\(layer)"]!.doubles()[neuron]
    return NeuronGradient(layer: layer, neuron: neuron, fanIn: fanIn, errors: errors, weightGradient: column,
                          biasGradient: bias, contributions: contributions, shares: shares, sumCheck: check)
}

/// Column j of a 2-D parameter tensor (incoming weights of neuron j), or element j of a bias.
public func neuronColumn(_ tensor: StepTensor, neuron: Int) -> [Double] {
    let values = tensor.doubles()
    guard tensor.shape.count == 2 else { return [values[neuron]] }
    let width = tensor.shape[1]
    return (0..<tensor.shape[0]).map { values[$0 * width + neuron] }
}
