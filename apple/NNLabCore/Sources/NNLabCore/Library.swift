// What the app shows in its library: training runs, their exports, saved traces and
// validation samples. Listing reads only small JSON files; an export is fully
// verified (ModelExport.open) when it is loaded for inference.

import Foundation

public struct ExportSummary: Sendable, Identifiable, Hashable {
    public var id: String { exportId }
    public let directory: URL
    public let exportId: String
    public let created: String
    public let modelId: String
    /// The plan-based level recorded at export time ("planned", "requested").
    public let plannedLevel: String
    public let parity: JSONValue
    public let hasSamples: Bool
    /// profile.json exists; whether it applies here is decided by `profileMatches`.
    public let hasProfile: Bool
    public let profileMatches: Bool
    public let profileResult: String?

    public static func == (a: ExportSummary, b: ExportSummary) -> Bool { a.directory == b.directory }
    public func hash(into hasher: inout Hasher) { hasher.combine(directory) }

    /// Parity counts from export.json: (samples, verify failures, prediction agreement).
    public var parityCounts: (samples: Int, failures: Int, agree: Int) {
        (parity["samples"]?.intValue ?? 0, parity["verify_failures"]?.intValue ?? -1,
         parity["prediction_agreement"]?.intValue ?? 0)
    }
}

public struct RunSummary: Sendable, Identifiable, Hashable {
    public var id: String { runId }
    public let directory: URL
    public let runId: String
    public let name: String
    public let status: String
    public let created: String
    public let dataKind: String
    public let layerSizes: [Int]
    public let epochsCompleted: Int
    public let bestEpoch: Int?
    /// The monitored value at the best epoch (val_loss by default) and its name.
    public let bestValue: Double?
    public let monitor: String
    public let testAccuracy: Double?
    public let exports: [ExportSummary]
    public let traceCount: Int
    /// Training-step traces in step_traces/ (Phase 4), newest first.
    public let stepTraces: [StepTraceSummary]

    public static func == (a: RunSummary, b: RunSummary) -> Bool { a.directory == b.directory }
    public func hash(into hasher: inout Hasher) { hasher.combine(directory) }

    public var architecture: String { layerSizes.map(String.init).joined(separator: "-") }
}

public enum Library {
    /// Runs under `root` (a folder of run directories, e.g. experiments/runs), newest first.
    public static func scan(_ root: URL) -> [RunSummary] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { return [] }
        return entries.compactMap(run).sorted { $0.created > $1.created }
    }

    public static func run(_ directory: URL) -> RunSummary? {
        guard let manifest = readJSON(directory.appendingPathComponent("manifest.json")),
              manifest["format"]?.stringValue == "nnlab-run-manifest",
              let runId = manifest["run_id"]?.stringValue else { return nil }
        let config = manifest["config"]
        let test = readJSON(directory.appendingPathComponent("test_evaluation.json"))
        let exportsDir = directory.appendingPathComponent("exports")
        let exports = ((try? FileManager.default.contentsOfDirectory(at: exportsDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { !$0.lastPathComponent.hasPrefix(".") }
            .compactMap(export)
            .sorted { $0.created > $1.created }
        let traces = (try? FileManager.default.contentsOfDirectory(atPath: directory.appendingPathComponent("traces").path))?
            .filter { !$0.hasPrefix(".") }.count ?? 0
        return RunSummary(
            directory: directory, runId: runId,
            name: config?["run_name"]?.stringValue ?? runId,
            status: manifest["status"]?.stringValue ?? "unknown",
            created: manifest["created"]?.stringValue ?? "",
            dataKind: config?["data"]?["kind"]?.stringValue ?? "?",
            layerSizes: config?["model"]?["layer_sizes"]?.arrayValue?.compactMap(\.intValue) ?? [],
            epochsCompleted: manifest["epochs_completed"]?.intValue ?? 0,
            bestEpoch: manifest["best_epoch"]?.intValue,
            bestValue: manifest["best_value"]?.doubleValue,
            monitor: config?["early_stopping"]?["monitor"]?.stringValue ?? "val_loss",
            testAccuracy: test?["test_accuracy"]?.doubleValue,
            exports: exports, traceCount: traces, stepTraces: StepTraceSummary.list(in: directory))
    }

    public static func export(_ directory: URL) -> ExportSummary? {
        guard let manifest = readJSON(directory.appendingPathComponent("export.json")),
              manifest["format"]?.stringValue == exportFormat,
              let exportId = manifest["export_id"]?.stringValue,
              let modelId = manifest["model"]?["model_id"]?.stringValue else { return nil }
        let profile = readJSON(directory.appendingPathComponent("profile.json"))
        let matches = profile.map { p in
            p["model_id"]?.stringValue == modelId
                && p["package_sha256"] == manifest["coreml"]?["package_sha256"]
                && p["macos"]?.stringValue == macOSVersion()
                && p["machine"]?.stringValue == machineModel()
        } ?? false
        return ExportSummary(
            directory: directory, exportId: exportId, created: manifest["created"]?.stringValue ?? "",
            modelId: modelId, plannedLevel: manifest["device_evidence"]?["level"]?.stringValue ?? "?",
            parity: manifest["parity"] ?? .null,
            hasSamples: FileManager.default.fileExists(atPath: directory.appendingPathComponent(samplesFile).path),
            hasProfile: profile != nil, profileMatches: matches,
            profileResult: profile?["result"]?.stringValue)
    }

    static func readJSON(_ url: URL) -> JSONValue? {
        guard let data = try? Data(contentsOf: url), data.count < 64 << 20 else { return nil }
        return try? JSONParser.parse(data)
    }
}

// MARK: - validation samples (nnlab.export.samples)

public let samplesFile = "samples.json"

public struct ValidationSamples: Sendable {
    public let count: Int
    public let shape: [Int]
    public let dtype: DType
    public let labels: [Int]
    public let sourceRows: [Int]
    public let modelId: String
    public let datasetFingerprint: String
    private let data: Data

    /// Opens samples.json and its data file, checking canonical form, size and SHA-256.
    public static func open(_ directory: URL) throws -> ValidationSamples {
        let header: Data
        do { header = try Data(contentsOf: directory.appendingPathComponent(samplesFile)) } catch {
            throw TraceError("the export has no validation samples")
        }
        let description = try JSONParser.parse(header)
        guard description["format"]?.stringValue == "nnlab-export-samples", description["version"] == .int(1),
              try CanonicalJSON.encode(description) == header,
              let count = description["count"]?.intValue, let file = description["file"]?.stringValue,
              !file.contains("/"),
              let shape = description["shape"]?.arrayValue?.compactMap(\.intValue),
              let dtype = description["dtype"]?.stringValue.flatMap(DType.init),
              let labels = description["labels"]?.arrayValue?.compactMap(\.intValue), labels.count == count,
              let rows = description["source_rows"]?.arrayValue?.compactMap(\.intValue), rows.count == count,
              let digest = description["sha256"]?.stringValue, let modelId = description["model_id"]?.stringValue,
              let fingerprint = description["dataset_fingerprint"]?.stringValue
        else { throw TraceError("samples.json is not a valid samples description") }
        let data = try Data(contentsOf: directory.appendingPathComponent(file), options: .alwaysMapped)
        guard data.count == count * shape.reduce(1, *) * dtype.size else { throw TraceError("the samples file has the wrong size") }
        guard sha256Hex(data) == digest else { throw TraceError("the samples file does not match its SHA-256") }
        return ValidationSamples(count: count, shape: shape, dtype: dtype, labels: labels, sourceRows: rows,
                                 modelId: modelId, datasetFingerprint: fingerprint, data: data)
    }

    /// Sample `index` as a one-sample input array (shape [1] + shape).
    public func input(_ index: Int) throws -> InputArray {
        guard index >= 0, index < count else { throw TraceError("sample index out of range") }
        let size = shape.reduce(1, *) * dtype.size
        return try InputArray(shape: [1] + shape, dtype: dtype, data: data.subdata(in: index * size..<(index + 1) * size))
    }

    /// The trace's input.source for sample `index`.
    public func source(_ index: Int) -> [String: JSONValue] {
        ["kind": .string("dataset_sample"), "split": .string("val"), "index": .int(Int64(index)),
         "source_row": .int(Int64(sourceRows[index])), "dataset_fingerprint": .string(datasetFingerprint)]
    }
}
