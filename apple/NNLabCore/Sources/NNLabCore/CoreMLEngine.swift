// The app's inference engine: the exported ML program's "trace" function on the Neural
// Engine (compute units cpuAndNeuralEngine), producing InferenceTrace v1 (D21, D24, D25).
//
// - Inputs are zero-padded to the fixed batch; each output row depends only on its own
//   input row, so padding rows are dropped.
// - Every tensor of the model pass (a0, z1, a1, ..., zL) is observed: it is an output of
//   the program, not recomputed here. Softmax, argmax and the ranking are computed on
//   the CPU from the observed logits, as in Python.
// - Device evidence (D25), recorded in every trace:
//     requested  Neural Engine compute units, but no plan confirms it
//     planned    MLComputePlan prefers the Neural Engine for every operation of trace
//     profiled   planned, and the export holds an Instruments record (profile.json,
//                written by `python -m nnlab.export.profile`) for this exact package,
//                model, macOS version and machine model that observed the model's
//                Neural Engine program and no CPU compute kernels during predictions
//   With cpuOnly (a control run) the level is "none".

import CoreML
import Darwin
import Foundation

public enum ComputeUnits: String, Sendable {
    case cpuAndNeuralEngine, cpuOnly

    var coreML: MLComputeUnits { self == .cpuOnly ? .cpuOnly : .cpuAndNeuralEngine }
}

public let profileFormat = "nnlab-ane-profile"

public func machineModel() -> String {
    var size = 0
    sysctlbyname("hw.model", nil, &size, nil, 0)
    var buffer = [UInt8](repeating: 0, count: max(size, 1))
    sysctlbyname("hw.model", &buffer, &size, nil, 0)
    return String(decoding: buffer.prefix { $0 != 0 }, as: UTF8.self)
}

public func macOSVersion() -> String {
    let os = ProcessInfo.processInfo.operatingSystemVersion
    return "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)"
}

public final class CoreMLEngine: @unchecked Sendable {
    public let export: ModelExport
    public let units: ComputeUnits
    public let evidence: JSONValue
    /// Preferred device per operation output of the trace function ("ANE", "CPU", "GPU").
    public let planDevices: [String: String]
    private let model: MLModel
    private let lock = NSLock()

    /// Compiles the package (into `cacheDirectory`, or a temporary directory) and loads it.
    public static func load(_ export: ModelExport, units: ComputeUnits = .cpuAndNeuralEngine,
                            cacheDirectory: URL? = nil) async throws -> CoreMLEngine {
        let compiledTemp = try await MLModel.compileModel(at: export.packageURL)
        var compiled = compiledTemp
        if let cacheDirectory {
            let fm = FileManager.default
            try fm.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
            let target = cacheDirectory.appendingPathComponent(String(export.modelId.dropFirst(7).prefix(16)) + ".mlmodelc")
            if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
            try fm.moveItem(at: compiledTemp, to: target)
            compiled = target
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units.coreML
        configuration.functionName = "trace"
        let model = try MLModel(contentsOf: compiled, configuration: configuration)

        var devices: [String: String] = [:]
        if let plan = try? await MLComputePlan.load(contentsOf: compiled, configuration: configuration),
           case let .program(program) = plan.modelStructure, let function = program.functions["trace"] {
            for op in function.block.operations {
                guard let usage = plan.deviceUsage(for: op) else { continue }
                let device: String
                switch usage.preferred {
                case .neuralEngine: device = "ANE"
                case .gpu: device = "GPU"
                case .cpu: device = "CPU"
                @unknown default: device = "?"
                }
                for output in op.outputs { devices[output.name] = device }
            }
        }
        let evidence = Self.evidence(export: export, units: units, devices: devices)
        return CoreMLEngine(export: export, units: units, model: model, evidence: evidence, planDevices: devices)
    }

    static func evidence(export: ModelExport, units: ComputeUnits, devices: [String: String]) -> JSONValue {
        func level(_ level: String, _ detail: String) -> JSONValue {
            .object(["level": .string(level), "detail": .string(detail)])
        }
        if units == .cpuOnly { return level("none", "CPU only (cpuOnly compute units)") }
        let preferred = Set(devices.values)
        guard !preferred.isEmpty else { return level("requested", "Neural Engine requested (cpuAndNeuralEngine); no compute plan") }
        guard preferred == ["ANE"] else {
            return level("requested", "Neural Engine requested; MLComputePlan prefers \(preferred.sorted())")
        }
        let planned = "MLComputePlan (cpuAndNeuralEngine): every operation of trace preferred on the Neural Engine"
        if let profile = Self.profileRecord(export), profile["result"]?.stringValue == "profiled",
           let created = profile["created"]?.stringValue, let detail = profile["detail"]?.stringValue {
            return level("profiled", "Instruments \(created): \(detail); \(planned)")
        }
        return level("planned", planned)
    }

    /// The export's Instruments record if it applies to this package on this machine and OS.
    public static func profileRecord(_ export: ModelExport) -> JSONValue? {
        guard let data = try? Data(contentsOf: export.directory.appendingPathComponent("profile.json")),
              let record = try? JSONParser.parse(data), (try? CanonicalJSON.encode(record)) == data,
              record["format"]?.stringValue == profileFormat, record["version"] == .int(1),
              record["model_id"]?.stringValue == export.modelId,
              record["package_sha256"] == export.manifest["coreml"]?["package_sha256"],
              record["macos"]?.stringValue == macOSVersion(),
              record["machine"]?.stringValue == machineModel()
        else { return nil }
        return record
    }

    private init(export: ModelExport, units: ComputeUnits, model: MLModel, evidence: JSONValue, planDevices: [String: String]) {
        self.export = export; self.units = units; self.model = model; self.evidence = evidence; self.planDevices = planDevices
    }

    public var backendDescription: JSONValue {
        .object([
            "name": .string("coreml"),
            "precision": .string("float16"),
            "versions": .object(["macos": .string(macOSVersion()), "nnlabcore": .string(nnlabCoreVersion)]),
            "function": .string("trace"),
            "compute_units": .string(units.rawValue),
            "device_evidence": evidence,
            "model_pass": .string("single"),
        ])
    }

    /// The trace function's outputs for up to `batch` rows of float32 model input.
    public func runModel(_ rows: [Float], count: Int) throws -> (outputs: [String: [Float]], durationNs: Int64) {
        let width = export.layerSizes[0]
        guard count >= 1, count <= export.batch, rows.count == count * width else {
            throw TraceError("the model takes 1...\(export.batch) rows of \(width) values")
        }
        let input = try MLMultiArray(shape: [NSNumber(value: export.batch), NSNumber(value: width)], dataType: .float32)
        input.withUnsafeMutableBytes { raw, strides in
            let p = raw.bindMemory(to: Float.self)
            p.initialize(repeating: 0)
            let rowStride = strides[0], colStride = strides[1]
            for r in 0..<count { for c in 0..<width { p[r * rowStride + c * colStride] = rows[r * width + c] } }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [export.inputName: MLFeatureValue(multiArray: input)])
        lock.lock()
        defer { lock.unlock() }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = try model.prediction(from: provider)
        let duration = Int64(DispatchTime.now().uptimeNanoseconds - start)
        var outputs: [String: [Float]] = [:]
        for name in export.traceOutputs {
            guard let array = result.featureValue(for: name)?.multiArrayValue else {
                throw TraceError("the model did not return \(name)")
            }
            let all = Self.floats(array)
            outputs[name] = Array(all.prefix(count * (all.count / export.batch)))
        }
        return (outputs, duration)
    }

    /// The values of a 2-D (or 1-D) multi-array in C order, honouring its strides: Neural
    /// Engine outputs pad their rows, so the buffer is not contiguous.
    static func floats(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue), strides = array.strides.map(\.intValue)
        let rows = shape.count == 1 ? 1 : shape.dropLast().reduce(1, *)
        let cols = shape.last ?? 0
        let rowStride = shape.count == 1 ? 0 : strides[strides.count - 2]
        let colStride = strides.last ?? 1
        precondition(shape.count <= 2, "expected at most two dimensions")
        let size: Int, load: (UnsafeRawBufferPointer, Int) -> Float
        switch array.dataType {
        case .float32: size = 4; load = { Float(bitPattern: $0.loadUnaligned(fromByteOffset: $1, as: UInt32.self)) }
        case .float16: size = 2; load = { halfToFloat($0.loadUnaligned(fromByteOffset: $1, as: UInt16.self)) }
        case .double: size = 8; load = { Float(Double(bitPattern: $0.loadUnaligned(fromByteOffset: $1, as: UInt64.self))) }
        default: preconditionFailure("unsupported output type \(array.dataType)")
        }
        var values = [Float](repeating: 0, count: rows * cols)
        array.withUnsafeBytes { raw in
            for r in 0..<rows {
                for c in 0..<cols { values[r * cols + c] = load(raw, (r * rowStride + c * colStride) * size) }
            }
        }
        return values
    }

    /// Runs one input (1...batch samples) from raw values through preprocessing, the model
    /// and postprocessing, and returns the complete trace.
    public func run(_ input: InputArray, source: [String: JSONValue] = [:], label: Int? = nil) throws -> InferenceTrace {
        let created = Self.timestamp()
        let n = input.shape[0]
        let layers = export.numLayers
        var tensors: [String: Tensor] = [:]
        var stages: [Stage] = []
        tensors["input"] = try .observed("input", role: "input", shape: input.shape, dtype: input.dtype, data: input.data)
        stages.append(Stage(id: "input", kind: "input", inputs: [], outputs: ["input"], note: "the input as given"))

        var x = input, previous = "input"
        var preprocessNs: Int64 = 0
        for (k, step) in export.preprocessing.enumerated() {
            let start = DispatchTime.now().uptimeNanoseconds
            x = try step.apply(x)
            let duration = Int64(DispatchTime.now().uptimeNanoseconds - start)
            preprocessNs += duration
            let id = "pre.\(k + 1)"
            tensors[id] = try .observed(id, role: "preprocessed", shape: x.shape, dtype: x.dtype, data: x.data)
            stages.append(Stage(id: id, kind: "preprocess", inputs: [previous], outputs: [id], durationNs: duration))
            previous = id
        }
        guard x.shape == [n, export.layerSizes[0]] else {
            throw TraceError("preprocessing produced shape \(x.shape), the model takes [\(n), \(export.layerSizes[0])]")
        }

        let (outputs, modelNs) = try runModel(doubles(data: x.data, dtype: x.dtype).map { Float($0) }, count: n)
        let single = "model executed in a single pass; see timing.model_pass_ns"
        func observe(_ id: String, role: String) throws {
            let values = outputs[id]!
            tensors[id] = try .observed(id, role: role, shape: [n, values.count / n], dtype: .float32, data: floatData(values))
        }
        try observe("a0", role: "model_input")
        stages.append(Stage(id: "model.input", kind: "model_input", inputs: [previous], outputs: ["a0"], note: single))
        for layer in 1...layers {
            try observe("z\(layer)", role: layer == layers ? "logits" : "pre_activation")
            stages.append(Stage(id: "L\(layer).linear", kind: "linear", layer: layer,
                                inputs: ["a\(layer - 1)", "W\(layer)", "b\(layer)"], outputs: ["z\(layer)"], note: single))
            if layer < layers {
                try observe("a\(layer)", role: "activation")
                stages.append(Stage(id: "L\(layer).relu", kind: "relu", layer: layer, inputs: ["z\(layer)"],
                                    outputs: ["a\(layer)"], note: single))
            }
        }

        let start = DispatchTime.now().uptimeNanoseconds
        let logits = outputs["z\(layers)"]!
        let classes = logits.count / n
        var probabilities: [Float] = [], prediction: [Int64] = [], ranking: [Int64] = []
        for row in 0..<n {
            let z = logits[row * classes..<(row + 1) * classes].map { Double($0) }
            let top = z.max()!
            let e = z.map { Foundation.exp($0 - top) }
            let total = e.reduce(0, +)
            probabilities += e.map { Float($0 / total) }
            let order = (0..<classes).sorted { a, b in
                let za = -logits[row * classes + a], zb = -logits[row * classes + b]
                return za < zb || (za == zb && a < b)
            }
            prediction.append(Int64(z.firstIndex(of: top)!))
            ranking += order.map { Int64($0) }
        }
        let postNs = Int64(DispatchTime.now().uptimeNanoseconds - start)
        let together = "postprocessing executed together; see timing.postprocess_ns"
        tensors["probabilities"] = try .observed("probabilities", role: "probabilities", shape: [n, classes],
                                                 dtype: .float32, data: floatData(probabilities))
        tensors["prediction"] = try .observed("prediction", role: "prediction", shape: [n], dtype: .int64,
                                              data: int64Data(prediction))
        tensors["ranking"] = try .observed("ranking", role: "ranking", shape: [n, classes], dtype: .int64,
                                           data: int64Data(ranking))
        stages.append(Stage(id: "post.softmax", kind: "postprocess", inputs: ["z\(layers)"], outputs: ["probabilities"], note: together))
        stages.append(Stage(id: "post.argmax", kind: "postprocess", inputs: ["z\(layers)"],
                            outputs: ["prediction", "ranking"], note: together))

        for layer in 1...layers {
            let w = "W\(layer)", b = "b\(layer)"
            tensors[w] = .parameter(w, shape: [export.layerSizes[layer - 1], export.layerSizes[layer]], dtype: .float32)
            tensors[b] = .parameter(b, shape: [export.layerSizes[layer]], dtype: .float32)
        }

        var sourceJSON = source
        if sourceJSON["kind"] == nil { sourceJSON["kind"] = .string("array") }
        sourceJSON["sha256"] = .string(sha256Hex(input.data))
        sourceJSON["shape"] = .array(input.shape.map { .int(Int64($0)) })
        sourceJSON["dtype"] = .string(input.dtype.rawValue)
        sourceJSON["label"] = label.map { .int(Int64($0)) } ?? .null

        return InferenceTrace(
            traceId: UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased(),
            created: created, mode: "instant", complete: true,
            model: export.modelDescription, backend: backendDescription,
            input: .object(["source": .object(sourceJSON),
                            "preprocessing": .array(export.preprocessing.map(\.json))]),
            stages: stages, tensors: tensors,
            expectedTensors: stages.flatMap(\.outputs) + export.paramOrder,
            output: .object(["logits": .string("z\(layers)"), "probabilities": .string("probabilities"),
                             "prediction": .string("prediction"), "ranking": .string("ranking")]),
            timing: .object(["model_pass_ns": .int(modelNs), "postprocess_ns": .int(postNs),
                             "preprocess_ns": .int(preprocessNs)]))
    }

    static func timestamp() -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        formatter.timeZone = TimeZone(identifier: "UTC")
        return formatter.string(from: Date())
    }
}

public let nnlabCoreVersion = "0.1.0"
