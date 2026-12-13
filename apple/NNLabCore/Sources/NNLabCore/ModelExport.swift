// Model exports (nnlab.export): export.json, params.bin and model.mlpackage.
//
// Opening an export checks everything the Python reader checks: canonical JSON, format
// and version, parameter bounds, alignment and SHA-256, the package digest, and that the
// parameters and spec hash to the recorded model_id (nnlab.inference.model).

import CryptoKit
import Foundation

public let exportFormat = "nnlab-model-export"
public let exportVersion: Int64 = 1

public struct ModelExport: Sendable {
    public let directory: URL
    public let manifest: JSONValue
    public let modelId: String
    public let layerSizes: [Int]
    /// "W1", "b1", ... as float32 in C order (W is in_out: rows = inputs).
    public let params: [String: [Float]]
    public let preprocessing: [PreprocessStep]
    public let batch: Int
    public let inputName: String
    public let traceOutputs: [String]

    public var numLayers: Int { layerSizes.count - 1 }
    public var packageURL: URL { directory.appendingPathComponent(manifest["coreml"]?["package"]?.stringValue ?? "model.mlpackage") }
    /// The `model` section of a trace.
    public var modelDescription: JSONValue { manifest["model"]! }
    public var paramOrder: [String] { (1...numLayers).flatMap { ["W\($0)", "b\($0)"] } }

    public static func open(_ directory: URL) throws -> ModelExport {
        let header: Data, blob: Data
        do {
            header = try Data(contentsOf: directory.appendingPathComponent("export.json"))
            blob = try Data(contentsOf: directory.appendingPathComponent("params.bin"))
        } catch {
            throw TraceError("could not read the export \(directory.lastPathComponent)")
        }
        let manifest = try JSONParser.parse(header)
        guard manifest["format"]?.stringValue == exportFormat, manifest["version"] == .int(exportVersion) else {
            throw TraceError("not an nnlab model export of a supported version")
        }
        guard try CanonicalJSON.encode(manifest) == header else { throw TraceError("export.json is not in canonical form") }
        guard manifest["params_bytes"]?.intValue == blob.count else { throw TraceError("params.bin has the wrong size") }
        guard let model = manifest["model"], let spec = model["spec"], let modelId = model["model_id"]?.stringValue,
              let sizes = spec["layer_sizes"]?.arrayValue?.compactMap(\.intValue), sizes.count >= 2,
              spec["dtype"]?.stringValue == "float32", let coreml = manifest["coreml"],
              let entries = manifest["params"]?.objectValue
        else { throw TraceError("export.json lacks the model, spec or Core ML description") }

        var params: [String: [Float]] = [:]
        var arrays: [String: JSONValue] = [:]
        for (name, entry) in entries {
            guard let shape = entry["shape"]?.arrayValue?.compactMap(\.intValue), entry["dtype"]?.stringValue == "float32",
                  let offset = entry["storage"]?["offset"]?.intValue, let nbytes = entry["storage"]?["nbytes"]?.intValue,
                  let digest = entry["sha256"]?.stringValue
            else { throw TraceError("parameter \(name) is described incompletely") }
            guard offset % tensorAlignment == 0, offset >= 0, offset + nbytes <= blob.count,
                  nbytes == shape.reduce(1, *) * 4
            else { throw TraceError("parameter \(name) is out of bounds or misaligned") }
            let bytes = blob.subdata(in: offset..<offset + nbytes)
            guard sha256Hex(bytes) == digest else { throw TraceError("parameter \(name) does not match its SHA-256") }
            params[name] = doubles(data: bytes, dtype: .float32).map { Float($0) }
            arrays[name] = .object(["dtype": .string("float32"), "shape": .array(shape.map { .int(Int64($0)) }),
                                    "sha256": .string(digest)])
        }
        let expected = Set((1..<sizes.count).flatMap { ["W\($0)", "b\($0)"] })
        guard Set(params.keys) == expected else { throw TraceError("params must be W1, b1, ..., WL, bL") }
        let body = JSONValue.object(["format": .string("nnlab-model"), "version": .int(1), "spec": spec,
                                     "arrays": .object(arrays)])
        guard "sha256:" + sha256Hex(try CanonicalJSON.encode(body)) == modelId else {
            throw TraceError("the parameters do not match the model_id")
        }
        let package = directory.appendingPathComponent(coreml["package"]?.stringValue ?? "model.mlpackage")
        guard try packageDigest(package) == coreml["package_sha256"]?.stringValue else {
            throw TraceError("model.mlpackage does not match its recorded digest")
        }
        guard let steps = manifest["input"]?["preprocessing"]?.arrayValue,
              let batch = coreml["batch"]?.intValue, let inputName = coreml["input"]?.stringValue,
              let outputs = coreml["functions"]?["trace"]?["outputs"]?.arrayValue?.compactMap(\.stringValue)
        else { throw TraceError("export.json lacks preprocessing or the trace function") }
        return ModelExport(directory: directory, manifest: manifest, modelId: modelId, layerSizes: sizes, params: params,
                           preprocessing: try steps.map(PreprocessStep.init(json:)), batch: batch,
                           inputName: inputName, traceOutputs: outputs)
    }
}

/// SHA-256 over (length-prefixed relative path, length-prefixed contents) of every file,
/// in the order Python sorts paths (by components); see nnlab.export.manifest.package_digest.
public func packageDigest(_ package: URL) throws -> String {
    let fm = FileManager.default
    guard let walker = fm.enumerator(at: package, includingPropertiesForKeys: [.isRegularFileKey]) else {
        throw TraceError("cannot list \(package.lastPathComponent)")
    }
    let root = package.standardizedFileURL.resolvingSymlinksInPath().pathComponents
    var files: [(rel: [String], url: URL)] = []
    for case let url as URL in walker where (try url.resourceValues(forKeys: [.isRegularFileKey])).isRegularFile == true {
        let parts = url.standardizedFileURL.resolvingSymlinksInPath().pathComponents
        files.append((Array(parts.dropFirst(root.count)), url))
    }
    files.sort { a, b in
        a.rel.lexicographicallyPrecedes(b.rel) { x, y in
            x.unicodeScalars.lexicographicallyPrecedes(y.unicodeScalars) { $0.value < $1.value }
        }
    }
    var hasher = SHA256()
    for file in files {
        for part in [Data(file.rel.joined(separator: "/").utf8), try Data(contentsOf: file.url)] {
            withUnsafeBytes(of: UInt64(part.count).littleEndian) { hasher.update(bufferPointer: $0) }
            hasher.update(data: part)
        }
    }
    return "sha256:" + hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
