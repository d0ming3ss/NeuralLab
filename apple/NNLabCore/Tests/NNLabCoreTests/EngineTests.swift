import Foundation
import Testing
@testable import NNLabCore

let exportURL = fixtures.appendingPathComponent("export")

struct Reference: Decodable {
    let model_id: String
    let logits: [[Double]]
    let model_input: [[Double]]
}

func reference() throws -> Reference {
    try JSONDecoder().decode(Reference.self, from: Data(contentsOf: fixtures.appendingPathComponent("reference.json")))
}

func fixtureImages() throws -> [UInt8] { [UInt8](try Data(contentsOf: fixtures.appendingPathComponent("images.u8"))) }

@Test func exportOpensWithAllChecks() throws {
    let export = try ModelExport.open(exportURL)
    #expect(export.modelId == (try reference()).model_id)
    #expect(export.layerSizes == [6, 5, 4, 3])
    #expect(export.batch == 8 && export.inputName == "x")
    #expect(export.traceOutputs == ["a0", "z1", "a1", "z2", "a2", "z3"])
    #expect(export.preprocessing.map(\.name) == ["flatten", "to_float", "normalize"])
}

@Test func tamperedExportsAreRejected() throws {
    let copy = try copyBundle(exportURL)
    defer { try? FileManager.default.removeItem(at: copy) }
    let params = copy.appendingPathComponent("params.bin")
    let original = try Data(contentsOf: params)
    var flipped = original
    flipped[0] ^= 0x40
    try flipped.write(to: params)
    #expect(throws: TraceError.self) { try ModelExport.open(copy) }
    try original.write(to: params)
    _ = try ModelExport.open(copy)

    let weights = copy.appendingPathComponent("model.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
    var weightData = try Data(contentsOf: weights)
    weightData[weightData.count - 1] ^= 1
    try weightData.write(to: weights)
    #expect(throws: TraceError.self) { try ModelExport.open(copy) }
}

@Test func preprocessingIsBitIdenticalToPython() throws {
    let export = try ModelExport.open(exportURL)
    let ref = try reference()
    var x = try InputArray.images(try fixtureImages(), count: 24, height: 2, width: 3)
    for step in export.preprocessing { x = try step.apply(x) }
    let values = doubles(data: x.data, dtype: x.dtype)
    #expect(values == ref.model_input.flatMap { $0 })
}

@Test func coreMLEngineProducesVerifiableTraces() async throws {
    let export = try ModelExport.open(exportURL)
    let engine = try await CoreMLEngine.load(export)
    let ref = try reference()
    let images = try fixtureImages()
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("nnlab-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: directory) }

    for (start, count) in [(0, 1), (1, 7), (8, 8), (16, 8)] {
        let input = try InputArray.images(Array(images[start * 6..<(start + count) * 6]), count: count, height: 2, width: 3)
        let trace = try engine.run(input, source: ["kind": .string("drawing")], label: count == 1 ? 2 : nil)
        #expect(trace.complete && trace.mode == "instant")
        #expect(trace.model["model_id"]?.stringValue == export.modelId)
        #expect(trace.backend["compute_units"]?.stringValue == "cpuAndNeuralEngine")
        // The Swift plan (merged package, trace function) agrees with the export's plan.
        let level = trace.backend["device_evidence"]?["level"]?.stringValue ?? ""
        let exported = export.manifest["device_evidence"]?["level"]?.stringValue
        #expect(exported == "planned" ? ["planned", "profiled"].contains(level) : level == "requested")
        #expect(Set(engine.planDevices.keys).isSuperset(of: ["z1", "z2", "z3"]))
        #expect(trace.expectedTensors == trace.stages.flatMap(\.outputs) + ["W1", "b1", "W2", "b2", "W3", "b3"])
        #expect(Set(trace.expectedTensors) == Set(trace.tensors.keys))
        let z = trace.tensors["z3"]!.doubles()
        #expect(trace.tensors["z3"]!.shape == [count, 3])
        for row in 0..<count {
            for k in 0..<3 {
                #expect(abs(z[row * 3 + k] - ref.logits[start + row][k]) < 0.05)
            }
        }
        let probabilities = trace.tensors["probabilities"]!.doubles()
        for row in 0..<count { #expect(abs(probabilities[row * 3..<row * 3 + 3].reduce(0, +) - 1) < 1e-5) }
        // a0 is the model input as the float16 program saw it.
        let a0 = trace.tensors["a0"]!.doubles(), pre = trace.tensors["pre.3"]!.doubles()
        for (a, p) in zip(a0, pre) { #expect(a == Double(Float(Float16(Float(p))))) }

        let written = try TraceBundle.write(trace, to: directory)
        let back = try TraceBundle.read(written)
        #expect(back.traceId == trace.traceId && back.tensors.count == trace.tensors.count)
    }
}

@Test func cpuOnlyControlClaimsNoNeuralEngine() async throws {
    let engine = try await CoreMLEngine.load(try ModelExport.open(exportURL), units: .cpuOnly)
    #expect(engine.evidence["level"]?.stringValue == "none")
    let trace = try engine.run(try InputArray.images(Array(try fixtureImages()[0..<6]), count: 1, height: 2, width: 3))
    #expect(trace.backend["compute_units"]?.stringValue == "cpuOnly")
}

@Test func engineRejectsWrongInputs() async throws {
    let engine = try await CoreMLEngine.load(try ModelExport.open(exportURL))
    #expect(throws: TraceError.self) { try engine.runModel([Float](repeating: 0, count: 9 * 6), count: 9) }
    #expect(throws: TraceError.self) {
        try engine.run(try InputArray.images([UInt8](repeating: 0, count: 8), count: 1, height: 2, width: 4))
    }
}
