// Float64 verification of a training-step trace: Swift port of
// nnlab.learning.verify.verify_step_trace (docs/learning.md). The same checks, names,
// bounds and notes. Matrix products sum in a different order than NumPy's BLAS, and
// exp/log come from a different library, so errors and bounds agree with Python to
// about 1e-12 relative, not bit for bit; pass/fail agree (cross-language test).
//
// The bit-exact checks and the replay need the math core and the run; they stay in
// Python.

import Accelerate
import Foundation

public let gradcheckStep = 1e-5
public let gradcheckFloor = 1e-4
public let gradcheckTolerance = 1e-3
public let gradcheckEntries = 16
public let lossAfterTolerance = 1e-5
private let tiny = 1e-30

/// A row-major float64 matrix.
struct Matrix {
    var rows: Int
    var cols: Int
    var values: [Double]

    init(rows: Int, cols: Int, values: [Double]) {
        precondition(values.count == rows * cols)
        self.rows = rows; self.cols = cols; self.values = values
    }

    init(_ tensor: StepTensor) {
        let shape = tensor.shape
        self.init(rows: shape.count == 2 ? shape[0] : 1, cols: shape.last!, values: tensor.doubles())
    }

    subscript(r: Int, c: Int) -> Double {
        get { values[r * cols + c] }
        set { values[r * cols + c] = newValue }
    }

    var transposed: Matrix {
        var out = [Double](repeating: 0, count: values.count)
        values.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                vDSP_mtransD(src.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(cols), vDSP_Length(rows))
            }
        }
        return Matrix(rows: cols, cols: rows, values: out)
    }

    var magnitude: Matrix { Matrix(rows: rows, cols: cols, values: values.map(abs)) }

    static func * (a: Matrix, b: Matrix) -> Matrix {
        precondition(a.cols == b.rows)
        var out = [Double](repeating: 0, count: a.rows * b.cols)
        a.values.withUnsafeBufferPointer { pa in
            b.values.withUnsafeBufferPointer { pb in
                out.withUnsafeMutableBufferPointer { pc in
                    vDSP_mmulD(pa.baseAddress!, 1, pb.baseAddress!, 1, pc.baseAddress!, 1,
                               vDSP_Length(a.rows), vDSP_Length(b.cols), vDSP_Length(a.cols))
                }
            }
        }
        return Matrix(rows: a.rows, cols: b.cols, values: out)
    }

    /// self + row vector (broadcast over rows).
    func adding(row: [Double]) -> Matrix {
        var out = self
        for r in 0..<rows { for c in 0..<cols { out.values[r * cols + c] += row[c] } }
        return out
    }

    var relu: Matrix { Matrix(rows: rows, cols: cols, values: values.map { max($0, 0) }) }
    var positivePattern: [Bool] { values.map { $0 > 0 } }
}

private func gamma(_ k: Int, _ u: Double) -> Double { Double(k) * u / (1 - Double(k) * u) }

/// `_bounded`: |value − exact| ≤ bound everywhere (shapes as flat arrays of equal length).
private func bounded(_ name: String, _ value: [Double], _ exact: [Double], _ bound: [Double],
                     note: String = "") -> StageCheck {
    guard value.count == exact.count else { return StageCheck(name, false, note: "shape mismatch") }
    for i in 0..<value.count where !(abs(value[i] - exact[i])).isFinite || !(bound.count == 1 ? bound[0] : bound[i]).isFinite {
        return StageCheck(name, false, note: "non-finite expected value or bound")
    }
    var ok = true, maxError = 0.0, maxBound = 0.0
    for i in 0..<value.count {
        let error = abs(value[i] - exact[i]), b = bound.count == 1 ? bound[0] : bound[i]
        if !(error <= b) { ok = false }
        if error > maxError { maxError = error }
        if b > maxBound { maxBound = b }
    }
    return StageCheck(name, ok, maxError, maxBound, note: note)
}

/// (log p, shifted z − m, lse) in float64, as `_log_softmax64`.
private func logSoftmax64(_ z: Matrix) -> (logP: Matrix, shifted: Matrix, lse: [Double]) {
    var shifted = z, lse = [Double](repeating: 0, count: z.rows)
    for r in 0..<z.rows {
        var m = -Double.infinity
        for c in 0..<z.cols { m = max(m, z[r, c]) }
        var sum = 0.0
        for c in 0..<z.cols {
            shifted[r, c] = z[r, c] - m
            sum += exp(shifted[r, c])
        }
        lse[r] = log(sum)
    }
    var logP = shifted
    for r in 0..<z.rows { for c in 0..<z.cols { logP[r, c] = shifted[r, c] - lse[r] } }
    return (logP, shifted, lse)
}

private func loss64(_ z: Matrix, _ y: [Int]) -> Double {
    let logP = logSoftmax64(z).logP
    var total = 0.0
    for (r, label) in y.enumerated() { total += -logP[r, label] }
    return total / Double(y.count)
}

/// Logits and ReLU patterns from the pre-activation of `layer` on, as `_forward_from`.
private func forwardFrom(_ layer: Int, _ z: Matrix, _ params: [String: Matrix], _ biases: [String: [Double]],
                         _ numLayers: Int) -> (Matrix, [[Bool]]) {
    var z = z, patterns: [[Bool]] = []
    var next = layer + 1
    while next <= numLayers {
        patterns.append(z.positivePattern)
        z = (z.relu * params["W\(next)"]!).adding(row: biases["b\(next)"]!)
        next += 1
    }
    return (z, patterns)
}

/// floor((k + 1/2)·size/count) for k < count, as `spread_entries`.
public func spreadEntries(size: Int, count: Int) -> [Int] {
    let count = min(count, size)
    return (0..<count).map { (2 * $0 + 1) * size / (2 * count) }
}

private struct StepContext {
    let step: TrainingStep
    let u: Double
    let numLayers: Int

    func matrix(_ name: String) -> Matrix { Matrix(step.tensors[name]!) }
    func values(_ name: String) -> [Double] { step.tensors[name]!.doubles() }
    var labels: [Int] { values("y").map { Int($0) } }
}

private func gradientCheck(_ ctx: StepContext) -> [StageCheck] {
    let numLayers = ctx.numLayers
    var weights: [String: Matrix] = [:], biases: [String: [Double]] = [:]
    for layer in 1...numLayers {
        weights["W\(layer)"] = ctx.matrix("W\(layer).before")
        biases["b\(layer)"] = ctx.values("b\(layer).before")
    }
    let y = ctx.labels
    var inputs = [ctx.matrix("A0")], pre: [Matrix] = []
    for layer in 1...numLayers {
        pre.append((inputs.last! * weights["W\(layer)"]!).adding(row: biases["b\(layer)"]!))
        if layer < numLayers { inputs.append(pre.last!.relu) }
    }
    let floor = gradcheckFloor * max(1.0, abs(loss64(pre.last!, y)))
    var checks: [StageCheck] = []
    for name in parameterNames(numLayers) {
        let layer = Int(name.dropFirst())!
        let grad = ctx.step.tensors["d\(name)"]!
        let g = grad.doubles()
        let half = gradcheckEntries / 2
        // np.argsort(|g|, kind="stable")[-half:]: ascending by |g|, ties by index.
        let order = (0..<g.count).sorted { (abs(g[$0]), $0) < (abs(g[$1]), $1) }
        let flat = Set(order.suffix(half)).union(spreadEntries(size: g.count, count: half)).sorted()
        let zBase = pre[layer - 1]
        let (_, basePatterns) = forwardFrom(layer, zBase, weights, biases, numLayers)
        let cols = grad.shape.last!
        var worst = 0.0, skipped = 0, used = 0
        for f in flat {
            let column = f % cols, row = f / cols
            var losses: [Double] = [], crossed = false
            for sign in [1.0, -1.0] {
                var z = zBase
                for r in 0..<z.rows {
                    let change = name.hasPrefix("W") ? inputs[layer - 1][r, row] : 1.0
                    z[r, column] += sign * gradcheckStep * change
                }
                let (logits, patterns) = forwardFrom(layer, z, weights, biases, numLayers)
                if patterns != basePatterns { crossed = true; break }
                losses.append(loss64(logits, y))
            }
            if crossed { skipped += 1; continue }
            let numeric = (losses[0] - losses[1]) / (2 * gradcheckStep)
            let analytic = g[f]
            let scale = max(abs(analytic), abs(numeric), floor)
            worst = max(worst, abs(analytic - numeric) / scale)
            used += 1
        }
        let note = "\(used) entries" + (skipped > 0 ? ", \(skipped) skipped (ReLU kink)" : "")
        checks.append(used == 0 ? StageCheck("gradcheck.\(name)", nil, note: note)
                      : StageCheck("gradcheck.\(name)", worst <= gradcheckTolerance, worst, gradcheckTolerance, note: note))
    }
    return checks
}

private func optimizerChecks(_ trace: StepTrace, _ ctx: StepContext) -> [StageCheck] {
    let settings = trace.optimizer
    let lr = settings["learning_rate"]!.doubleValue!
    let u = ctx.u
    var checks: [StageCheck] = []
    for name in parameterNames(ctx.numLayers) {
        let g = ctx.values("d\(name)"), p = ctx.values("\(name).before"), pAfter = ctx.values("\(name).after")
        if trace.optimizerName == "sgd" {
            let update = g.map { lr * $0 }
            checks.append(bounded("sgd.\(name)", pAfter, zip(p, update).map { $0 - $1 },
                                  (0..<p.count).map { 3 * u * abs(update[$0]) + 2 * u * abs(pAfter[$0]) + tiny }))
            continue
        }
        let b1 = settings["beta1"]!.doubleValue!, b2 = settings["beta2"]!.doubleValue!
        let eps = settings["eps"]!.doubleValue!
        let (tBefore, t) = ctx.step.optimizerT!
        let m = tBefore != 0 ? ctx.values("m.\(name).before") : [Double](repeating: 0, count: p.count)
        let v = tBefore != 0 ? ctx.values("v.\(name).before") : [Double](repeating: 0, count: p.count)
        let mAfter = ctx.values("m.\(name).after"), vAfter = ctx.values("v.\(name).after")
        let n = p.count
        checks.append(bounded("adam.m.\(name)", mAfter, (0..<n).map { b1 * m[$0] + (1 - b1) * g[$0] },
                              (0..<n).map { 4 * u * (b1 * abs(m[$0]) + (1 - b1) * abs(g[$0])) + tiny }))
        checks.append(bounded("adam.v.\(name)", vAfter, (0..<n).map { b2 * v[$0] + (1 - b2) * g[$0] * g[$0] },
                              (0..<n).map { 6 * u * (b2 * v[$0] + (1 - b2) * g[$0] * g[$0]) + tiny }))
        let bias1 = 1 - pow(b1, Double(t)), bias2 = 1 - pow(b2, Double(t))
        let update = (0..<n).map { lr * (mAfter[$0] / bias1) / ((vAfter[$0] / bias2).squareRoot() + eps) }
        checks.append(bounded("adam.\(name)", pAfter, (0..<n).map { p[$0] - update[$0] },
                              (0..<n).map { 16 * u * abs(update[$0]) + 2 * u * abs(pAfter[$0]) + tiny }))
    }
    return checks
}

/// Every check of one step, named "step k.<check>", as `verify_step`.
public func verifyTrainingStep(_ trace: StepTrace, _ step: TrainingStep, gradcheck: Bool = true) -> [StageCheck] {
    let dtype = trace.dtype
    let u = dtype == .float32 ? Double(Float.ulpOfOne) / 2 : Double.ulpOfOne / 2
    let numLayers = trace.numLayers
    let ctx = StepContext(step: step, u: u, numLayers: numLayers)
    let n = step.size
    var checks: [StageCheck] = []

    for layer in 1...numLayers {
        let a = ctx.matrix("A\(layer - 1)"), w = ctx.matrix("W\(layer).before"), b = ctx.values("b\(layer).before")
        let exact = (a * w).adding(row: b)
        let scale = (a.magnitude * w.magnitude).adding(row: b.map(abs))
        let g = gamma(w.rows + 2, u)
        checks.append(bounded("L\(layer).linear", ctx.values("Z\(layer)"), exact.values,
                              scale.values.map { g * $0 + tiny }))
        if layer < numLayers {
            let z = ctx.values("Z\(layer)"), out = ctx.values("A\(layer)")
            checks.append(StageCheck("L\(layer).relu", out == z.map { max($0, 0) }))
        }
    }

    let y = ctx.labels
    let z = ctx.matrix("Z\(numLayers)")
    let (logP, shifted, lse) = logSoftmax64(z)
    let classes = z.cols
    var perSample64: [Double] = [], sampleBound: [Double] = []
    for r in 0..<n {
        perSample64.append(-logP[r, y[r]])
        var largest = 0.0
        for c in 0..<classes { largest = max(largest, abs(shifted[r, c])) }
        sampleBound.append(4 * u * (largest + lse[r] + Double(classes) + 4))
    }
    let perSample = bounded("loss.per_sample", ctx.values("loss_per_sample"), perSample64,
                            sampleBound.map { $0 + tiny })
    let lossValue = perSample64.withUnsafeBufferPointer { numpyPairwiseSum($0) } / Double(n)
    let lossBound = sampleBound.withUnsafeBufferPointer { numpyPairwiseSum($0) } / Double(n)
        + Double(n) * u * abs(lossValue) + tiny
    let lossError = abs(step.loss - lossValue)
    checks.append(StageCheck("loss", lossError <= lossBound, lossError, lossBound))
    checks.append(perSample)

    var expected = [Double](repeating: 0, count: n * classes)
    for r in 0..<n {
        for c in 0..<classes {
            expected[r * classes + c] = (exp(logP[r, c]) - (c == y[r] ? 1 : 0)) / Double(n)
        }
    }
    checks.append(bounded("dlogits", ctx.values("dlogits"), expected, [40 * u / Double(n) + tiny]))

    var errors: [Int: Matrix] = [numLayers: ctx.matrix("dlogits")]
    for layer in stride(from: 1, to: numLayers, by: 1) { errors[layer] = ctx.matrix("D\(layer)") }
    for layer in stride(from: numLayers - 1, through: 1, by: -1) {
        let upper = errors[layer + 1]!, w = ctx.matrix("W\(layer + 1).before")
        let mask = ctx.values("Z\(layer)").map { $0 > 0 }
        let product = upper * w.transposed
        let exact = zip(product.values, mask).map { $1 ? $0 : 0 }
        let g = gamma(w.cols + 2, u)
        let bound = (upper.magnitude * w.magnitude.transposed).values.map { g * $0 + tiny }
        var check = bounded("D\(layer)", errors[layer]!.values, exact, bound)
        if check.passed == true, zip(errors[layer]!.values, mask).contains(where: { !$1 && $0 != 0 }) {
            check = StageCheck(check.stage, false, check.maxError, check.bound, note: "non-zero where ReLU was inactive")
        }
        checks.append(check)
    }

    for layer in 1...numLayers {
        let a = ctx.matrix("A\(layer - 1)"), d = errors[layer]!
        let g = gamma(n + 2, u)
        let at = a.transposed
        checks.append(bounded("dW\(layer)", ctx.values("dW\(layer)"), (at * d).values,
                              (at.magnitude * d.magnitude).values.map { g * $0 + tiny }))
        var sums = [Double](repeating: 0, count: d.cols), magnitudes = sums
        for r in 0..<d.rows {
            for c in 0..<d.cols { sums[c] += d[r, c]; magnitudes[c] += abs(d[r, c]) }
        }
        checks.append(bounded("db\(layer)", ctx.values("db\(layer)"), sums, magnitudes.map { g * $0 + tiny }))
    }

    if gradcheck { checks.append(contentsOf: gradientCheck(ctx)) }
    checks.append(contentsOf: optimizerChecks(trace, ctx))

    for name in parameterNames(numLayers) {
        let before = step.tensors["\(name).before"]!, after = step.tensors["\(name).after"]!
        let stored = step.tensors["\(name).delta"]!
        let same: Bool
        if dtype == .float32 {
            same = stored.floats() == zip(after.floats(), before.floats()).map { $0 - $1 }
        } else {
            same = stored.doubles() == zip(after.doubles(), before.doubles()).map { $0 - $1 }
        }
        checks.append(StageCheck("delta.\(name)", same))
    }

    var a = ctx.matrix("A0"), zAfter = a
    for layer in 1...numLayers {
        zAfter = (a * ctx.matrix("W\(layer).after")).adding(row: ctx.values("b\(layer).after"))
        a = zAfter.relu
    }
    let after64 = loss64(zAfter, y)
    let tolerance = lossAfterTolerance * max(1.0, abs(after64))
    let error = abs(step.lossAfter - after64)
    checks.append(StageCheck("loss_after", error <= tolerance, error, tolerance, note: "measured tolerance, not a rounding bound"))
    return checks.map { StageCheck("step \(step.index).\($0.stage)", $0.passed, $0.maxError, $0.bound, note: $0.note) }
}

/// Every check of every step, plus the chain between steps, as `verify_step_trace`.
public func verifyStepTrace(_ trace: StepTrace, gradcheck: Bool = true) -> [StageCheck] {
    var checks: [StageCheck] = []
    var stateNames = parameterNames(trace.numLayers)
    if trace.optimizerName == "adam" {
        stateNames += ["m", "v"].flatMap { m in parameterNames(trace.numLayers).map { "\(m).\($0)" } }
    }
    for (position, step) in trace.steps.enumerated() {
        checks.append(contentsOf: verifyTrainingStep(trace, step, gradcheck: gradcheck))
        if position > 0 {
            let previous = trace.steps[position - 1]
            let same = stateNames.allSatisfy {
                step.tensors["\($0).before"]!.doubles() == previous.tensors["\($0).after"]!.doubles()
            }
            checks.append(StageCheck("step \(step.index).chain", same,
                                     note: "state before equals the previous step's state after"))
        }
    }
    return checks
}
