// TrainingStepTrace v1 (Phase 4, D34) in Swift: a strict reader of the bundles that
// nnlab.learning.bundle writes (docs/learning.md).
//
//   <directory>/<trace_id>/step_trace.json   JSON: format "nnlab.training_step_trace", version 1
//   <directory>/<trace_id>/tensors.bin       every tensor, 64-byte aligned, little-endian
//
// The reader accepts exactly what the Python reader accepts: the same keys, tensor names
// and kinds, shapes and dtypes of the contract, steps that follow each other, hashes,
// summaries (min, max, mean, l2 recomputed as NumPy does), no overlap, finite values,
// no user-specific paths. A cross-language test feeds both the same bundles.

import Foundation

public let stepTraceFormat = "nnlab.training_step_trace"
public let stepTraceVersion: Int64 = 1
public let stepTraceMaxSteps = 32

public struct StepTraceError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

/// One tensor of a step; `data` is a view of the little-endian bytes in tensors.bin.
public struct StepTensor: Sendable {
    public let name: String
    public let shape: [Int]
    public let dtype: DType
    public let data: Data

    public var availability: String { stepTensorKind(name)?.availability ?? "" }
    public var how: String { stepTensorKind(name)?.how ?? "" }
    public var count: Int { shape.reduce(1, *) }
    public func doubles() -> [Double] { NNLabCore.doubles(data: data, dtype: dtype) }

    /// The values in the model dtype, as Float (float32 tensors).
    public func floats() -> [Float] {
        data.withUnsafeBytes { raw in
            (0..<count).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
    }
}

public struct TrainingStep: Sendable {
    public let index: Int
    public let epoch: Int
    public let batch: Int
    public let globalStep: Int
    public let rows: [Int]
    public let sourceRows: [Int]
    public let loss: Double
    public let lossAfter: Double
    /// Adam's timestep before and after the step; nil for SGD.
    public let optimizerT: (before: Int, after: Int)?
    public let tensors: [String: StepTensor]

    public var size: Int { rows.count }
    public func tensor(_ name: String) -> StepTensor? { tensors[name] }
}

public struct StepTrace: Sendable {
    public let traceId: String
    public let created: String
    public let runId: String
    public let source: JSONValue
    public let model: JSONValue
    public let optimizer: JSONValue
    public let training: JSONValue
    public let dataset: JSONValue
    public let environment: JSONValue
    public let environmentDifferences: [String]
    public let inRun: Bool
    public let steps: [TrainingStep]

    public var layerSizes: [Int] { model["layer_sizes"]!.arrayValue!.map { $0.intValue! } }
    public var dtype: DType { DType(rawValue: model["dtype"]!.stringValue!)! }
    public var numLayers: Int { layerSizes.count - 1 }
    public var optimizerName: String { optimizer["name"]!.stringValue! }
}

/// "W1", "b1", ..., "WL", "bL".
public func parameterNames(_ numLayers: Int) -> [String] {
    (1...max(numLayers, 1)).flatMap { ["W\($0)", "b\($0)"] }
}

private func fullMatch(_ text: String, _ pattern: String) -> Bool {
    text.range(of: "^(?:\(pattern))$", options: .regularExpression) != nil
}

/// (availability, how it was obtained) of a tensor name, as nnlab.learning.trace.tensor_kind.
public func stepTensorKind(_ name: String) -> (availability: String, how: String)? {
    // Python's \d also matches non-ASCII digits; [0-9] here, and such names fail elsewhere.
    if fullMatch(name, #"A[0-9]+|Z[0-9]+"#) { return ("observed", "MLP.forward_trace on the observed parameters and batch") }
    if name == "y" { return ("observed", "the labels of the batch from training_batches") }
    if name == "dlogits" { return ("observed", "cross_entropy_grad(ZL, y), as train_step calls it") }
    if fullMatch(name, #"d[Wb][0-9]+"#) { return ("observed", "MLP.backward(dlogits), as train_step calls it") }
    if fullMatch(name, #"(?:[mv]\.)?[Wb][0-9]+\.(?:before|after)"#) { return ("observed", "backend state_dict before / after train_step") }
    if name == "loss_per_sample" { return ("derived", "-log_softmax(ZL)[i, y_i]") }
    if fullMatch(name, #"D[0-9]+"#) { return ("derived", "D_(l-1) = (D_l @ W_l.T) * ReLU'(Z_(l-1)), D_L = dlogits") }
    if fullMatch(name, #"[Wb][0-9]+\.delta"#) { return ("derived", "<p>.after - <p>.before") }
    return nil
}

/// Every tensor of one step: name -> (shape, dtype), as nnlab.learning.trace.expected_tensors.
public func expectedStepTensors(layerSizes: [Int], optimizer: String, tBefore: Int?, batch n: Int,
                                dtype: String) -> [String: ([Int], String)] {
    let layers = layerSizes.count - 1
    var shapes: [String: ([Int], String)] = [:]
    for layer in 0..<layers { shapes["A\(layer)"] = ([n, layerSizes[layer]], dtype) }
    for layer in stride(from: 1, through: layers, by: 1) { shapes["Z\(layer)"] = ([n, layerSizes[layer]], dtype) }
    for layer in stride(from: 1, to: layers, by: 1) { shapes["D\(layer)"] = ([n, layerSizes[layer]], dtype) }
    shapes["y"] = ([n], "int64")
    shapes["loss_per_sample"] = ([n], dtype)
    shapes["dlogits"] = ([n, layerSizes[layers]], dtype)
    for layer in stride(from: 1, through: layers, by: 1) {
        let params: [(String, [Int])] = [("W\(layer)", [layerSizes[layer - 1], layerSizes[layer]]),
                                         ("b\(layer)", [layerSizes[layer]])]
        for (name, shape) in params {
            shapes["d\(name)"] = (shape, dtype)
            for suffix in ["before", "after", "delta"] { shapes["\(name).\(suffix)"] = (shape, dtype) }
            if optimizer == "adam" {
                for moment in ["m", "v"] {
                    shapes["\(moment).\(name).after"] = (shape, dtype)
                    if let t = tBefore, t != 0 { shapes["\(moment).\(name).before"] = (shape, dtype) }
                }
            }
        }
    }
    return shapes
}

/// min, max, mean and L2 norm in float64, as nnlab.learning.trace.summarize (NumPy's
/// pairwise summation for the mean and for the sum of squares).
public func stepSummary(_ values: [Double]) -> JSONValue {
    var lo = values[0], hi = values[0]
    for v in values {
        if v < lo { lo = v }
        if v > hi { hi = v }
    }
    let mean = values.withUnsafeBufferPointer { numpyPairwiseSum($0) } / Double(values.count)
    let squares = values.map { $0 * $0 }
    let l2 = squares.withUnsafeBufferPointer { numpyPairwiseSum($0) }.squareRoot()
    return .object(["min": .double(lo), "max": .double(hi), "mean": .double(mean), "l2": .double(l2)])
}

// MARK: - reading

private let topKeys: Set<String> = ["format", "version", "trace_id", "created", "run_id", "source", "model",
                                    "optimizer", "training", "dataset", "environment",
                                    "environment_differences", "in_run", "steps", "blob_bytes"]
private let stepKeys: Set<String> = ["index", "epoch", "batch", "global_step", "rows", "source_rows", "loss",
                                     "loss_after", "optimizer_t", "tensors"]
private let tensorKeys: Set<String> = ["availability", "how", "shape", "dtype", "summary", "storage", "sha256"]

private func exactKeys(_ value: JSONValue?, _ keys: Set<String>, _ name: String) throws -> [String: JSONValue] {
    guard let object = value?.objectValue, Set(object.keys) == keys else {
        let got = value?.objectValue.map { CanonicalJSON.sortedKeys($0.keys).joined(separator: ", ") } ?? "not an object"
        throw StepTraceError("\(name) must have exactly the keys \(CanonicalJSON.sortedKeys(keys)), got \(got)")
    }
    return object
}

private func noPrivatePaths(_ value: JSONValue, _ name: String) throws {
    switch value {
    case let .string(s):
        if containsUserPath(s) { throw StepTraceError("\(name) contains a user-specific or absolute path") }
    case let .array(items):
        for (i, item) in items.enumerated() { try noPrivatePaths(item, "\(name)[\(i)]") }
    case let .object(members):
        for (key, item) in members {
            if containsUserPath(key) { throw StepTraceError("a key of \(name) contains a user-specific or absolute path") }
            try noPrivatePaths(item, "\(name).\(key)")
        }
    default: break
    }
}

/// A non-negative integer (JSON integer, not a bool).
private func nonNegative(_ v: JSONValue?) -> Int? {
    guard case let .int(i)? = v, i >= 0 else { return nil }
    return Int(i)
}

private func positive(_ v: JSONValue?) -> Int? { nonNegative(v).flatMap { $0 >= 1 ? $0 : nil } }

private func number(_ v: JSONValue?) -> Double? {
    switch v {
    case let .int(i)?: return Double(i)
    case let .double(d)?: return d
    default: return nil
    }
}

public enum StepTraceBundle {
    public static let traceFile = "step_trace.json"
    public static let tensorFile = "tensors.bin"
    public static let directoryName = "step_traces"
    static let maxJSONBytes = 16 << 20
    static let maxBlobBytes = 256 << 20

    public static func read(_ directory: URL) throws -> StepTrace {
        let header: Data, blob: Data
        do {
            header = try Data(contentsOf: directory.appendingPathComponent(traceFile))
            blob = try Data(contentsOf: directory.appendingPathComponent(tensorFile), options: .alwaysMapped)
        } catch {
            throw StepTraceError("could not read step trace \(directory.lastPathComponent): \(error.localizedDescription)")
        }
        guard blob.count <= maxBlobBytes else { throw StepTraceError("tensors.bin is too large") }
        return try decode(header: header, blob: blob)
    }

    public static func decode(header: Data, blob: Data) throws -> StepTrace {
        guard header.count <= maxJSONBytes else { throw StepTraceError("step_trace.json is too large") }
        guard header.allSatisfy({ $0 < 0x80 }) else { throw StepTraceError("step_trace.json is not valid ASCII JSON") }
        let root: JSONValue
        do { root = try JSONParser.parse(header) } catch {
            throw StepTraceError("step_trace.json is not valid ASCII JSON: \(error)")
        }
        let top = try exactKeys(root, topKeys, "step_trace.json")
        guard top["format"] == .string(stepTraceFormat), top["version"] == .int(stepTraceVersion) else {
            throw StepTraceError("not a \(stepTraceFormat) v\(stepTraceVersion) bundle")
        }
        try noPrivatePaths(root, "step trace")
        guard case let .int(blobBytes)? = top["blob_bytes"], blobBytes == Int64(blob.count) else {
            throw StepTraceError("tensors.bin has \(blob.count) bytes, step_trace.json says otherwise")
        }
        guard let rawSteps = top["steps"]!.arrayValue else { throw StepTraceError("steps must be a list") }
        var spans: [(Int, Int)] = []
        var steps: [TrainingStep] = []
        for (offset, raw) in rawSteps.enumerated() {
            let position = offset + 1
            let step = try exactKeys(raw, stepKeys, "step \(position)")
            guard let rawTensors = step["tensors"]!.objectValue else {
                throw StepTraceError("step \(position): tensors must be an object")
            }
            var tensors: [String: StepTensor] = [:]
            for (name, rawEntry) in rawTensors {
                let entry = try exactKeys(rawEntry, tensorKeys, "step \(position) tensor \(name)")
                guard let kind = stepTensorKind(name) else { throw StepTraceError("unknown tensor name \(name)") }
                guard entry["availability"] == .string(kind.availability), entry["how"] == .string(kind.how) else {
                    throw StepTraceError("step \(position): \(name) must be \(kind.availability) (\(kind.how))")
                }
                let (tensor, span) = try readArray(name, entry, blob)
                guard entry["summary"]!.pythonEquals(stepSummary(tensor.doubles())) else {
                    throw StepTraceError("step \(position): the summary of \(name) does not match")
                }
                spans.append(span)
                tensors[name] = tensor
            }
            var t: (Int, Int)?
            switch step["optimizer_t"]! {
            case .null: t = nil
            case let .array(pair) where pair.count == 2:
                guard case let .int(before) = pair[0], case let .int(after) = pair[1] else {
                    throw StepTraceError("step \(position): optimizer_t must be (t, t + 1)")
                }
                t = (Int(before), Int(after))
            default: throw StepTraceError("step \(position): optimizer_t must be null or [t, t + 1]")
            }
            var lists: [[Int]] = []
            for key in ["rows", "source_rows"] {
                guard let items = step[key]!.arrayValue else {
                    throw StepTraceError("step \(position): \(key) must be a list of integers")
                }
                lists.append(try items.map {
                    guard case let .int(i) = $0 else { throw StepTraceError("step \(position): \(key) must be a list of integers") }
                    return Int(i)
                })
            }
            steps.append(try makeStep(step, rows: lists[0], sourceRows: lists[1], t: t, tensors: tensors))
        }
        spans.sort { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        for (a, b) in zip(spans, spans.dropFirst()) where b.0 < a.1 {
            throw StepTraceError("two tensors overlap in tensors.bin")
        }
        guard let differences = top["environment_differences"]!.arrayValue else {
            throw StepTraceError("environment_differences must be a list")
        }
        return try makeTrace(top, differences: differences, steps: steps)
    }

    static func readArray(_ name: String, _ entry: [String: JSONValue], _ blob: Data) throws -> (StepTensor, (Int, Int)) {
        guard let storage = entry["storage"]!.objectValue, Set(storage.keys) == ["offset", "nbytes"] else {
            throw StepTraceError("tensor \(name) needs storage {offset, nbytes}")
        }
        guard let offset = nonNegative(storage["offset"]), let nbytes = nonNegative(storage["nbytes"]) else {
            throw StepTraceError("tensor \(name): offset and nbytes must be non-negative integers")
        }
        guard offset % tensorAlignment == 0 else { throw StepTraceError("tensor \(name) is not 64-byte aligned") }
        guard offset + nbytes <= blob.count else { throw StepTraceError("tensor \(name) extends beyond tensors.bin") }
        guard let rawShape = entry["shape"]!.arrayValue else { throw StepTraceError("tensor \(name): invalid shape") }
        let shape = try rawShape.map { v -> Int in
            guard let n = nonNegative(v) else { throw StepTraceError("tensor \(name): invalid shape") }
            return n
        }
        guard let dtypeName = entry["dtype"]!.stringValue, ["float32", "float64", "int64"].contains(dtypeName),
              let dtype = DType(rawValue: dtypeName) else {
            throw StepTraceError("tensor \(name): invalid dtype")
        }
        guard shape.reduce(1, *) * dtype.size == nbytes else {
            throw StepTraceError("tensor \(name): \(nbytes) bytes do not fit \(dtypeName) \(shape)")
        }
        let start = blob.startIndex + offset
        let raw = blob.subdata(in: start..<(start + nbytes))
        guard entry["sha256"] == .string(sha256Hex(raw)) else { throw StepTraceError("tensor \(name): SHA-256 mismatch") }
        return (StepTensor(name: name, shape: shape, dtype: dtype, data: raw), (offset, offset + nbytes))
    }

    static func makeStep(_ step: [String: JSONValue], rows: [Int], sourceRows: [Int], t: (Int, Int)?,
                         tensors: [String: StepTensor]) throws -> TrainingStep {
        var ids: [Int] = []
        for key in ["index", "epoch", "batch", "global_step"] {
            guard let value = positive(step[key]) else { throw StepTraceError("step \(key) must be a positive integer") }
            ids.append(value)
        }
        guard !rows.isEmpty, rows.count == sourceRows.count, rows.min()! >= 0, sourceRows.min()! >= 0 else {
            throw StepTraceError("rows and source_rows must be equally long, non-empty, >= 0")
        }
        guard Set(rows).count == rows.count else { throw StepTraceError("a batch cannot hold a training row twice") }
        guard let loss = number(step["loss"]), loss.isFinite, let lossAfter = number(step["loss_after"]),
              lossAfter.isFinite else {
            throw StepTraceError("step loss and loss_after must be finite numbers")
        }
        if let t, t.0 < 0 || t.1 != t.0 + 1 { throw StepTraceError("optimizer_t must be (t, t + 1)") }
        return TrainingStep(index: ids[0], epoch: ids[1], batch: ids[2], globalStep: ids[3], rows: rows,
                            sourceRows: sourceRows, loss: loss, lossAfter: lossAfter,
                            optimizerT: t.map { (before: $0.0, after: $0.1) }, tensors: tensors)
    }

    static func makeTrace(_ top: [String: JSONValue], differences: [JSONValue], steps: [TrainingStep]) throws -> StepTrace {
        guard let traceId = top["trace_id"]!.stringValue, fullMatch(traceId, "[0-9a-f]{32}") else {
            throw StepTraceError("trace_id must be 32 lowercase hex digits")
        }
        for key in ["created", "run_id"] {
            guard let s = top[key]!.stringValue, !s.isEmpty else { throw StepTraceError("\(key) must be a non-empty string") }
        }
        for key in ["source", "model", "optimizer", "training", "dataset", "environment"] {
            guard top[key]!.objectValue != nil else { throw StepTraceError("\(key) must be an object") }
        }
        let environmentDifferences = try differences.map {
            guard let s = $0.stringValue else { throw StepTraceError("environment_differences must be strings") }
            return s
        }
        guard let inRun = top["in_run"]!.boolValue else { throw StepTraceError("in_run must be true or false") }
        let trace = StepTrace(traceId: traceId, created: top["created"]!.stringValue!, runId: top["run_id"]!.stringValue!,
                              source: top["source"]!, model: top["model"]!, optimizer: top["optimizer"]!,
                              training: top["training"]!, dataset: top["dataset"]!, environment: top["environment"]!,
                              environmentDifferences: environmentDifferences, inRun: inRun, steps: steps)
        try checkSource(trace.source)
        try checkModel(trace)
        try checkSteps(trace)
        return trace
    }

    static func checkSource(_ source: JSONValue) throws {
        let object = source.objectValue!
        guard let kind = object["kind"]?.stringValue, ["best", "latest", "init"].contains(kind) else {
            throw StepTraceError("source.kind must be best, latest or init")
        }
        let keys: Set<String> = kind == "init" ? ["kind", "config_hash"]
            : ["kind", "checkpoint", "sha256", "epochs_completed", "step"]
        guard Set(object.keys) == keys else { throw StepTraceError("source must have the keys \(CanonicalJSON.sortedKeys(keys))") }
        if kind != "init" {
            guard object["checkpoint"] == .string("checkpoints/\(kind).npz") else {
                throw StepTraceError("source.checkpoint must name the checkpoint of its kind")
            }
            for key in ["epochs_completed", "step"] where nonNegative(object[key]) == nil {
                throw StepTraceError("source.\(key) must be an integer >= 0")
            }
        }
    }

    static func checkModel(_ trace: StepTrace) throws {
        let model = trace.model.objectValue!, optimizer = trace.optimizer.objectValue!
        let training = trace.training.objectValue!
        guard Set(model.keys) == ["layer_sizes", "dtype", "num_parameters"] else {
            throw StepTraceError("model must have layer_sizes, dtype and num_parameters")
        }
        guard let rawSizes = model["layer_sizes"]!.arrayValue, rawSizes.count >= 2,
              rawSizes.allSatisfy({ positive($0) != nil }) else {
            throw StepTraceError("invalid layer_sizes")
        }
        let sizes = rawSizes.map { positive($0)! }
        guard let dtype = model["dtype"]!.stringValue, ["float32", "float64"].contains(dtype) else {
            throw StepTraceError("model dtype must be float32 or float64")
        }
        let count = zip(sizes, sizes.dropFirst()).reduce(0) { $0 + $1.0 * $1.1 + $1.1 }
        guard model["num_parameters"]!.pythonEquals(.int(Int64(count))) else {
            throw StepTraceError("num_parameters must be \(count)")
        }
        let name = optimizer["name"]?.stringValue
        let keys = Set(["name", "learning_rate"]).union(name == "adam" ? ["beta1", "beta2", "eps"] : [])
        guard name == "sgd" || name == "adam", Set(optimizer.keys) == keys else {
            throw StepTraceError("optimizer must be sgd or adam with the keys \(CanonicalJSON.sortedKeys(keys))")
        }
        for key in keys.subtracting(["name"]) where number(optimizer[key]) == nil {
            throw StepTraceError("optimizer.\(key) must be a number")
        }
        guard Set(training.keys) == ["batch_size", "shuffle", "drop_last", "num_batches"] else {
            throw StepTraceError("training must have batch_size, shuffle, drop_last, num_batches")
        }
        for key in ["batch_size", "num_batches"] where positive(training[key]) == nil {
            throw StepTraceError("training.\(key) must be a positive integer")
        }
    }

    static func checkSteps(_ trace: StepTrace) throws {
        let steps = trace.steps
        guard (1...stepTraceMaxSteps).contains(steps.count) else {
            throw StepTraceError("a trace holds 1 to \(stepTraceMaxSteps) steps, got \(steps.count)")
        }
        let sizes = trace.layerSizes, dtype = trace.model["dtype"]!.stringValue!
        let adam = trace.optimizerName == "adam"
        let numBatches = trace.training["num_batches"]!.intValue!, batchSize = trace.training["batch_size"]!.intValue!
        for (offset, step) in steps.enumerated() {
            let position = offset + 1
            guard step.index == position else { throw StepTraceError("step \(position) has index \(step.index)") }
            guard adam == (step.optimizerT != nil) else {
                throw StepTraceError("step \(position): optimizer_t must be given for Adam only")
            }
            guard step.batch <= numBatches else { throw StepTraceError("step \(position): batch \(step.batch) > \(numBatches)") }
            guard step.size <= batchSize else { throw StepTraceError("step \(position) holds more samples than batch_size") }
            if offset > 0 {
                let previous = steps[offset - 1]
                let follows = (step.epoch == previous.epoch && step.batch == previous.batch + 1)
                    || (previous.batch == numBatches && step.epoch == previous.epoch + 1 && step.batch == 1)
                guard follows, step.globalStep == previous.globalStep + 1 else {
                    throw StepTraceError("step \(position) does not follow step \(position - 1)")
                }
                if adam, step.optimizerT!.before != previous.optimizerT!.after {
                    throw StepTraceError("step \(position): Adam timestep does not continue")
                }
            }
            let expected = expectedStepTensors(layerSizes: sizes, optimizer: trace.optimizerName,
                                               tBefore: step.optimizerT?.before, batch: step.size, dtype: dtype)
            guard Set(step.tensors.keys) == Set(expected.keys) else {
                let missing = CanonicalJSON.sortedKeys(Set(expected.keys).subtracting(step.tensors.keys))
                let extra = CanonicalJSON.sortedKeys(Set(step.tensors.keys).subtracting(expected.keys))
                throw StepTraceError("step \(position): missing tensors \(missing), unexpected \(extra)")
            }
            for (name, (shape, kind)) in expected {
                let tensor = step.tensors[name]!
                guard tensor.shape == shape, tensor.dtype.rawValue == kind else {
                    throw StepTraceError("step \(position): \(name) must be \(kind) \(shape)")
                }
                if tensor.dtype != .int64, !tensor.doubles().allSatisfy(\.isFinite) {
                    throw StepTraceError("step \(position): \(name) holds non-finite values")
                }
            }
            let labels = step.tensors["y"]!.doubles()
            guard labels.min()! >= 0, labels.max()! < Double(sizes.last!) else {
                throw StepTraceError("step \(position): labels outside [0, \(sizes.last!))")
            }
        }
    }
}
