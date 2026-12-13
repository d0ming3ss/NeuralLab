// InferenceTrace v1 (D19) in Swift: the same bundle format as nnlab.inference.bundle.
//
//   <directory>/<trace_id>/trace.json    canonical JSON (see JSON.swift)
//   <directory>/<trace_id>/tensors.bin   data of every observed/derived tensor, sorted by
//                                        id, each at a multiple of 64 bytes, little-endian
//
// Reading is strict (exact keys, canonical form, sizes, alignment, bounds, overlap,
// SHA-256, summaries recomputed exactly as NumPy does). Writing goes through a hidden
// temporary directory that is renamed into place; an existing bundle is never replaced.

import CryptoKit
import Foundation

public let traceFormat = "nnlab-inference-trace"
public let traceVersion: Int64 = 1
public let tensorAlignment = 64

public struct TraceError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

public enum DType: String, Sendable, CaseIterable {
    case uint8, float16, float32, float64, int64

    public var size: Int {
        switch self {
        case .uint8: 1
        case .float16: 2
        case .float32: 4
        case .float64, .int64: 8
        }
    }
}

public enum Availability: String, Sendable {
    case observed, parameter, derived, unavailable
    var hasData: Bool { self == .observed || self == .derived }
}

/// One tensor of a trace. `data` holds the little-endian bytes of observed/derived tensors.
public struct Tensor: Sendable {
    public var id: String
    public var role: String
    public var availability: Availability
    public var shape: [Int]?
    public var dtype: DType?
    public var reason: String?
    public var parameter: String?
    public var formula: String?
    public var sources: [String]
    public var summary: JSONValue
    public var data: Data?

    public var count: Int { shape?.reduce(1, *) ?? 0 }

    /// An observed tensor; the summary is computed from the data.
    public static func observed(_ id: String, role: String, shape: [Int], dtype: DType, data: Data) throws -> Tensor {
        guard shape.reduce(1, *) * dtype.size == data.count else {
            throw TraceError("tensor \(id): \(data.count) bytes do not match shape \(shape) \(dtype)")
        }
        return Tensor(id: id, role: role, availability: .observed, shape: shape, dtype: dtype, reason: nil,
                      parameter: nil, formula: nil, sources: [],
                      summary: summarize(data: data, dtype: dtype), data: data)
    }

    public static func parameter(_ id: String, shape: [Int], dtype: DType) -> Tensor {
        Tensor(id: id, role: "parameter", availability: .parameter, shape: shape, dtype: dtype, reason: nil,
               parameter: id, formula: nil, sources: [], summary: .null, data: nil)
    }

    /// The values as Double (any dtype), in C order.
    public func doubles() -> [Double] {
        guard let data, let dtype else { return [] }
        return NNLabCore.doubles(data: data, dtype: dtype)
    }

    public func floats() -> [Float] { doubles().map { Float($0) } }
}

public struct Stage: Sendable, Equatable {
    public var id: String
    public var kind: String
    public var layer: Int?
    public var inputs: [String]
    public var outputs: [String]
    public var durationNs: Int64?
    public var note: String?

    public init(id: String, kind: String, layer: Int? = nil, inputs: [String], outputs: [String],
                durationNs: Int64? = nil, note: String? = nil) {
        self.id = id; self.kind = kind; self.layer = layer; self.inputs = inputs
        self.outputs = outputs; self.durationNs = durationNs; self.note = note
    }
}

public struct InferenceTrace: Sendable {
    public var traceId: String
    public var created: String
    public var mode: String
    public var complete: Bool
    public var model: JSONValue
    public var backend: JSONValue
    public var input: JSONValue
    public var stages: [Stage]
    public var tensors: [String: Tensor]
    public var expectedTensors: [String]
    public var output: JSONValue
    public var timing: JSONValue

    public func tensor(_ id: String) -> Tensor? { tensors[id] }
    public var predictedClass: Int? {
        guard let id = output["prediction"]?.stringValue, let t = tensors[id] else { return nil }
        return t.doubles().first.map { Int($0) }
    }
}

// MARK: - values and summaries

func doubles(data: Data, dtype: DType) -> [Double] {
    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [Double] in
        let n = raw.count / dtype.size
        switch dtype {
        case .uint8: return raw.bindMemory(to: UInt8.self).map { Double($0) }
        case .float16:
            return (0..<n).map { Double(halfToFloat(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)))) }
        case .float32:
            return (0..<n).map { Double(Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))) }
        case .float64:
            return (0..<n).map { Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self))) }
        case .int64:
            return (0..<n).map { Double(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self))) }
        }
    }
}

/// IEEE 754 binary16 to Float, exactly (portable: Float16 is unavailable on x86_64 macOS).
public func halfToFloat(_ bits: UInt16) -> Float {
    let sign: Float = bits & 0x8000 != 0 ? -1 : 1
    let exponent = Int((bits >> 10) & 0x1F), fraction = Float(bits & 0x3FF)
    switch exponent {
    case 0: return sign * fraction * 0x1p-24
    case 31: return fraction == 0 ? sign * .infinity : .nan
    default: return sign * (1 + fraction / 1024) * Float(sign: .plus, exponent: exponent - 15, significand: 1)
    }
}

/// NumPy's pairwise summation of float64 (numpy/_core/src/umath/loops_utils.h.src):
/// blocks of at most 128 values use 8 interleaved accumulators; longer runs split in
/// two at a multiple of 8. `values.mean()` is this sum divided by the count.
public func numpyPairwiseSum(_ a: UnsafeBufferPointer<Double>) -> Double {
    let n = a.count
    if n < 8 {
        var res = 0.0
        for x in a { res += x }
        return res
    }
    if n <= 128 {
        var r = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
        var i = 8
        while i < n - (n % 8) {
            r.0 += a[i]; r.1 += a[i + 1]; r.2 += a[i + 2]; r.3 += a[i + 3]
            r.4 += a[i + 4]; r.5 += a[i + 5]; r.6 += a[i + 6]; r.7 += a[i + 7]
            i += 8
        }
        var res = ((r.0 + r.1) + (r.2 + r.3)) + ((r.4 + r.5) + (r.6 + r.7))
        while i < n { res += a[i]; i += 1 }
        return res
    }
    var n2 = n / 2
    n2 -= n2 % 8
    return numpyPairwiseSum(UnsafeBufferPointer(rebasing: a[0..<n2]))
        + numpyPairwiseSum(UnsafeBufferPointer(rebasing: a[n2..<n]))
}

/// min, max, mean, positive (as nnlab.inference.trace.summarize), or {"nonfinite": n}.
public func summarize(data: Data, dtype: DType) -> JSONValue {
    let values = doubles(data: data, dtype: dtype)
    let nonfinite = values.lazy.filter { !$0.isFinite }.count
    if nonfinite > 0 { return .object(["nonfinite": .int(Int64(nonfinite))]) }
    guard !values.isEmpty else { return .null }
    var lo = values[0], hi = values[0], positive: Int64 = 0
    for v in values {
        if v < lo { lo = v }
        if v > hi { hi = v }
        if v > 0 { positive += 1 }
    }
    let mean = values.withUnsafeBufferPointer { numpyPairwiseSum($0) } / Double(values.count)
    return .object(["min": .double(lo), "max": .double(hi), "mean": .double(mean), "positive": .int(positive)])
}

// MARK: - reading

private let topKeys: Set<String> = ["format", "version", "trace_id", "created", "mode", "complete", "model",
                                    "backend", "input", "stages", "tensors", "expected_tensors", "output",
                                    "timing", "blob_bytes"]
private let tensorKeys: Set<String> = ["role", "availability", "shape", "dtype", "reason", "parameter",
                                       "formula", "sources", "summary", "storage", "sha256"]
private let stageKeys: Set<String> = ["id", "kind", "layer", "inputs", "outputs", "duration_ns", "note"]

func exact(_ value: JSONValue?, _ keys: Set<String>, _ name: String) throws -> [String: JSONValue] {
    guard let o = value?.objectValue else { throw TraceError("\(name) must be an object") }
    guard Set(o.keys) == keys else {
        throw TraceError("\(name) has keys \(CanonicalJSON.sortedKeys(o.keys)), expected \(CanonicalJSON.sortedKeys(keys))")
    }
    return o
}

func optionalString(_ v: JSONValue?, _ name: String) throws -> String? {
    guard let v, !v.isNull else { return nil }
    guard let s = v.stringValue else { throw TraceError("\(name) must be a string or null") }
    return s
}

func stringList(_ v: JSONValue?, _ name: String) throws -> [String] {
    guard let items = v?.arrayValue else { throw TraceError("\(name) must be a list") }
    return try items.map { guard let s = $0.stringValue else { throw TraceError("\(name) must hold strings") }; return s }
}

public func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

public enum TraceBundle {
    public static let traceFile = "trace.json"
    public static let tensorFile = "tensors.bin"

    public static func read(_ directory: URL) throws -> InferenceTrace {
        let header: Data, blob: Data
        do {
            header = try Data(contentsOf: directory.appendingPathComponent(traceFile))
            blob = try Data(contentsOf: directory.appendingPathComponent(tensorFile), options: .alwaysMapped)
        } catch {
            throw TraceError("could not read the trace bundle \(directory.lastPathComponent)")
        }
        return try decode(header: header, blob: blob)
    }

    public static func decode(header: Data, blob: Data) throws -> InferenceTrace {
        let root: JSONValue
        do { root = try JSONParser.parse(header) } catch { throw TraceError("trace.json is not valid JSON: \(error)") }
        let top = try exact(root, topKeys, "trace")
        guard top["format"]?.stringValue == traceFormat, top["version"] == .int(traceVersion) else {
            throw TraceError("not an nnlab inference trace of version 1")
        }
        guard try CanonicalJSON.encode(root) == header else { throw TraceError("trace.json is not in canonical form") }
        guard top["blob_bytes"]?.intValue == blob.count else { throw TraceError("tensors.bin has the wrong size") }

        var tensors: [String: Tensor] = [:]
        var spans: [(Int, Int)] = []
        guard let tensorObjects = top["tensors"]?.objectValue else { throw TraceError("tensors must be an object") }
        for (id, value) in tensorObjects {
            let e = try exact(value, tensorKeys, "tensors[\(id)]")
            guard let availability = e["availability"]?.stringValue.flatMap(Availability.init) else {
                throw TraceError("tensor \(id): unknown availability")
            }
            let shape: [Int]? = try e["shape"]!.isNull ? nil : e["shape"]!.arrayValue?.map {
                guard let i = $0.intValue, i >= 0 else { throw TraceError("tensor \(id): invalid shape") }
                return i
            }
            let dtype: DType? = try e["dtype"]!.isNull ? nil : {
                guard let d = e["dtype"]!.stringValue.flatMap(DType.init) else { throw TraceError("tensor \(id): unknown dtype") }
                return d
            }()
            var data: Data? = nil
            if availability.hasData {
                guard let shape, let dtype, let storage = e["storage"]?.objectValue,
                      let offset = storage["offset"]?.intValue, let nbytes = storage["nbytes"]?.intValue,
                      storage.count == 2
                else { throw TraceError("tensor \(id): missing storage") }
                guard offset >= 0, offset % tensorAlignment == 0, nbytes == shape.reduce(1, *) * dtype.size,
                      offset + nbytes <= blob.count
                else { throw TraceError("tensor \(id): storage out of bounds, misaligned or of the wrong size") }
                let bytes = blob.subdata(in: offset..<offset + nbytes)
                guard e["sha256"]?.stringValue == sha256Hex(bytes) else { throw TraceError("tensor \(id): SHA-256 mismatch") }
                guard summarize(data: bytes, dtype: dtype).pythonEquals(e["summary"]!) else {
                    throw TraceError("tensor \(id): summary does not match its data")
                }
                spans.append((offset, offset + nbytes))
                data = bytes
            } else {
                guard e["storage"]!.isNull, e["sha256"]!.isNull else {
                    throw TraceError("tensor \(id) is \(availability.rawValue) and must not have data")
                }
            }
            tensors[id] = Tensor(
                id: id, role: e["role"]?.stringValue ?? "", availability: availability, shape: shape, dtype: dtype,
                reason: try optionalString(e["reason"], "reason"), parameter: try optionalString(e["parameter"], "parameter"),
                formula: try optionalString(e["formula"], "formula"), sources: try stringList(e["sources"], "sources"),
                summary: e["summary"]!, data: data)
        }
        spans.sort { $0.0 < $1.0 }
        for (a, b) in zip(spans, spans.dropFirst()) where b.0 < a.1 { throw TraceError("tensor data regions overlap") }

        guard let stageValues = top["stages"]?.arrayValue else { throw TraceError("stages must be a list") }
        let stages = try stageValues.enumerated().map { i, value -> Stage in
            let e = try exact(value, stageKeys, "stages[\(i)]")
            guard let id = e["id"]?.stringValue, let kind = e["kind"]?.stringValue else { throw TraceError("stages[\(i)]: id and kind") }
            return Stage(id: id, kind: kind, layer: e["layer"]?.intValue, inputs: try stringList(e["inputs"], "inputs"),
                         outputs: try stringList(e["outputs"], "outputs"),
                         durationNs: e["duration_ns"]?.intValue.map(Int64.init), note: try optionalString(e["note"], "note"))
        }
        guard let traceId = top["trace_id"]?.stringValue, let created = top["created"]?.stringValue,
              let mode = top["mode"]?.stringValue, let complete = top["complete"]?.boolValue
        else { throw TraceError("trace_id, created, mode and complete are required") }
        return InferenceTrace(traceId: traceId, created: created, mode: mode, complete: complete,
                              model: top["model"]!, backend: top["backend"]!, input: top["input"]!, stages: stages,
                              tensors: tensors, expectedTensors: try stringList(top["expected_tensors"], "expected_tensors"),
                              output: top["output"]!, timing: top["timing"]!)
    }

    // MARK: writing

    public static func encode(_ trace: InferenceTrace) throws -> (header: Data, blob: Data) {
        var blob = Data()
        var tensorJSON: [String: JSONValue] = [:]
        for id in CanonicalJSON.sortedKeys(trace.tensors.keys) {
            let t = trace.tensors[id]!
            var storage = JSONValue.null, digest = JSONValue.null
            if t.availability.hasData {
                guard let data = t.data else { throw TraceError("tensor \(id) has no data") }
                blob.append(Data(count: (tensorAlignment - blob.count % tensorAlignment) % tensorAlignment))
                storage = .object(["offset": .int(Int64(blob.count)), "nbytes": .int(Int64(data.count))])
                digest = .string(sha256Hex(data))
                blob.append(data)
            }
            func opt(_ s: String?) -> JSONValue { s.map(JSONValue.string) ?? .null }
            tensorJSON[id] = .object([
                "role": .string(t.role), "availability": .string(t.availability.rawValue),
                "shape": t.shape.map { .array($0.map { .int(Int64($0)) }) } ?? .null,
                "dtype": opt(t.dtype?.rawValue), "reason": opt(t.reason), "parameter": opt(t.parameter),
                "formula": opt(t.formula), "sources": .array(t.sources.map(JSONValue.string)),
                "summary": t.summary, "storage": storage, "sha256": digest,
            ])
        }
        let stages: [JSONValue] = trace.stages.map { s in
            .object(["id": .string(s.id), "kind": .string(s.kind), "layer": s.layer.map { .int(Int64($0)) } ?? .null,
                     "inputs": .array(s.inputs.map(JSONValue.string)), "outputs": .array(s.outputs.map(JSONValue.string)),
                     "duration_ns": s.durationNs.map(JSONValue.int) ?? .null, "note": s.note.map(JSONValue.string) ?? .null])
        }
        let root = JSONValue.object([
            "format": .string(traceFormat), "version": .int(traceVersion), "trace_id": .string(trace.traceId),
            "created": .string(trace.created), "mode": .string(trace.mode), "complete": .bool(trace.complete),
            "model": trace.model, "backend": trace.backend, "input": trace.input, "stages": .array(stages),
            "tensors": .object(tensorJSON), "expected_tensors": .array(trace.expectedTensors.map(JSONValue.string)),
            "output": trace.output, "timing": trace.timing, "blob_bytes": .int(Int64(blob.count)),
        ])
        return (try CanonicalJSON.encode(root), blob)
    }

    /// Writes `<directory>/<trace_id>/`; returns that URL. Never overwrites.
    @discardableResult
    public static func write(_ trace: InferenceTrace, to directory: URL) throws -> URL {
        let (header, blob) = try encode(trace)
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let target = directory.appendingPathComponent(trace.traceId)
        guard !fm.fileExists(atPath: target.path) else { throw TraceError("trace bundle \(trace.traceId) already exists") }
        let temp = directory.appendingPathComponent(".\(trace.traceId).\(UUID().uuidString)")
        try fm.createDirectory(at: temp, withIntermediateDirectories: false)
        do {
            for (name, data) in [(traceFile, header), (tensorFile, blob)] {
                let url = temp.appendingPathComponent(name)
                guard fm.createFile(atPath: url.path, contents: data) else { throw TraceError("could not write \(name)") }
                let handle = try FileHandle(forWritingTo: url)
                try handle.synchronize()
                try handle.close()
            }
            try fm.moveItem(at: temp, to: target)
        } catch {
            try? fm.removeItem(at: temp)
            throw error
        }
        return target
    }
}
