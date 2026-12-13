import Foundation
import Testing
@testable import NNLabCore

func temporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("nnlab-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

@Test func libraryListsRunsAndTheirExports() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let run = root.appendingPathComponent("20261213T000000Z-demo-abc123")
    try FileManager.default.createDirectory(at: run.appendingPathComponent("exports"), withIntermediateDirectories: true)
    try FileManager.default.copyItem(at: exportURL, to: run.appendingPathComponent("exports/fixture"))
    let manifest = JSONValue.object([
        "format": .string("nnlab-run-manifest"), "run_id": .string("20261213T000000Z-demo-abc123"),
        "status": .string("completed"), "created": .string("2026-12-13T00:00:00.000Z"),
        "epochs_completed": .int(3), "best_epoch": .int(2), "best_value": .double(0.25),
        "config": .object(["run_name": .string("demo"), "data": .object(["kind": .string("mnist")]),
                           "model": .object(["layer_sizes": .array([.int(6), .int(5), .int(4), .int(3)])])]),
    ])
    try CanonicalJSON.encode(manifest).write(to: run.appendingPathComponent("manifest.json"))
    try Data("{\"test_accuracy\":0.5}".utf8).write(to: run.appendingPathComponent("test_evaluation.json"))
    try FileManager.default.createDirectory(at: root.appendingPathComponent("not-a-run"), withIntermediateDirectories: true)

    let runs = Library.scan(root)
    #expect(runs.count == 1)
    let summary = try #require(runs.first)
    #expect(summary.name == "demo" && summary.architecture == "6-5-4-3" && summary.bestEpoch == 2)
    #expect(summary.testAccuracy == 0.5 && summary.dataKind == "mnist")
    let export = try #require(summary.exports.first)
    #expect(export.modelId == (try reference()).model_id)
    #expect(export.hasSamples && !export.hasProfile && !export.profileMatches)
    #expect(export.parityCounts.samples == 24 && export.parityCounts.failures == 0 && export.parityCounts.agree == 24)
}

@Test func validationSamplesAreVerified() throws {
    let samples = try ValidationSamples.open(exportURL)
    #expect(samples.count == 24 && samples.shape == [2, 3] && samples.dtype == .uint8)
    let images = try fixtureImages()
    #expect([UInt8](try samples.input(5).data) == Array(images[30..<36]))
    #expect(samples.source(5)["index"] == .int(5))
    #expect(throws: TraceError.self) { try samples.input(24) }

    let copy = try copyBundle(exportURL)
    defer { try? FileManager.default.removeItem(at: copy) }
    let file = copy.appendingPathComponent("samples.u8")
    var data = try Data(contentsOf: file)
    data[0] ^= 1
    try data.write(to: file)
    #expect(throws: TraceError.self) { try ValidationSamples.open(copy) }
}
