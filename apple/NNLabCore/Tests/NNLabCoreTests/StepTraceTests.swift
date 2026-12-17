import Foundation
import Testing
@testable import NNLabCore

private let stepFixtures = fixtures.appendingPathComponent("steptrace")

private func loadHeader(_ name: String) throws -> (JSONValue, Data) {
    let directory = stepFixtures.appendingPathComponent(name)
    let header = try JSONParser.parse(Data(contentsOf: directory.appendingPathComponent(StepTraceBundle.traceFile)))
    return (header, try Data(contentsOf: directory.appendingPathComponent(StepTraceBundle.tensorFile)))
}

/// Replace the value at a path of object keys.
private func setting(_ value: JSONValue, _ path: [String], to new: JSONValue?) -> JSONValue {
    guard let key = path.first, case var .object(members) = value else { return new ?? .null }
    if path.count == 1 {
        members[key] = new
    } else {
        members[key] = setting(members[key]!, Array(path.dropFirst()), to: new)
    }
    return .object(members)
}

private func firstStep(_ header: JSONValue, _ transform: (JSONValue) -> JSONValue) -> JSONValue {
    var steps = header["steps"]!.arrayValue!
    steps[0] = transform(steps[0])
    return setting(header, ["steps"], to: .array(steps))
}

@Test func readsTheFixtureTraces() throws {
    let adam = try StepTraceBundle.read(stepFixtures.appendingPathComponent("adam-init"))
    #expect(adam.layerSizes == [5, 6, 4, 3] && adam.dtype == .float32 && adam.optimizerName == "adam")
    #expect(adam.steps.map(\.globalStep) == [1, 2, 3] && adam.inRun)
    #expect(adam.steps[0].optimizerT! == (0, 1))
    #expect(adam.steps[0].tensors["m.W1.before"] == nil && adam.steps[1].tensors["m.W1.before"] != nil)
    #expect(adam.steps[0].tensors["W2.before"]!.shape == [6, 4])
    #expect(adam.steps[0].tensors["A0"]!.availability == "observed")
    #expect(adam.steps[0].tensors["D1"]!.availability == "derived")
    let sgd = try StepTraceBundle.read(stepFixtures.appendingPathComponent("sgd-latest"))
    #expect(sgd.dtype == .float64 && sgd.optimizerName == "sgd" && sgd.steps.allSatisfy { $0.optimizerT == nil })
    #expect(sgd.source["kind"] == .string("latest"))
}

@Test func verificationMatchesPython() throws {
    let expected = try JSONParser.parse(Data(contentsOf: stepFixtures.appendingPathComponent("expected.json"))).objectValue!
    #expect(expected.count == 2)
    for (name, entry) in expected {
        let trace = try StepTraceBundle.read(stepFixtures.appendingPathComponent(name))
        #expect(entry["trace_id"]?.stringValue == trace.traceId)
        let got = verifyStepTrace(trace)
        let want = entry["checks"]!.arrayValue!
        #expect(got.map(\.stage) == want.map { $0["stage"]!.stringValue! }, "\(name)")
        for (g, w) in zip(got, want) {
            let passed: Bool? = { if case let .bool(b)? = w["passed"] { return b }; return nil }()
            #expect(g.passed == passed && g.note == w["note"]!.stringValue!, "\(name) \(g.stage)")
            let error = w["max_error"]!.doubleValue
            if g.stage.contains(".gradcheck.") {
                #expect(abs((g.maxError ?? 0) - (error ?? 0)) <= 1e-5, "\(name) \(g.stage)")
            } else if let e = g.maxError, let error {
                #expect(e == error || abs(e - error) <= 1e-6 * max(abs(e), abs(error)), "\(name) \(g.stage) \(e) \(error)")
            }
            if let b = g.bound, let wb = w["bound"]!.doubleValue {
                #expect(abs(b - wb) <= 1e-9 * max(abs(b), abs(wb)), "\(name) \(g.stage) bound")
            }
        }
        #expect(got.allSatisfy { $0.passed == true }, "\(name)")
    }
}

@Test func readerRejectsInvalidBundles() throws {
    let (header, blob) = try loadHeader("adam-init")
    let cases: [(String, JSONValue, Data)] = [
        ("extra key", setting(header, ["extra"], to: .int(1)), blob),
        ("version", setting(header, ["version"], to: .int(2)), blob),
        ("kind", firstStep(header) { setting($0, ["tensors", "D1", "availability"], to: .string("observed")) }, blob),
        ("summary", firstStep(header) { setting($0, ["tensors", "W1.after", "summary", "l2"], to: .double(1)) }, blob),
        ("missing tensor", firstStep(header) { setting($0, ["tensors", "dW2"], to: nil) }, blob),
        ("private path", setting(header, ["run_id"], to: .string("/Users/someone/run")), blob),
        ("optimizer_t", firstStep(header) { setting($0, ["optimizer_t"], to: .array([.int(0), .int(2)])) }, blob),
        ("sha", header, Data([0xff, 0xff, 0xff, 0xff]) + blob.dropFirst(4)),
        ("blob size", header, blob.dropLast(8)),
    ]
    for (name, json, data) in cases {
        #expect(throws: StepTraceError.self, "\(name)") {
            try StepTraceBundle.decode(header: CanonicalJSON.encode(json), blob: data)
        }
    }
    // The unchanged header, re-encoded, is still accepted.
    _ = try StepTraceBundle.decode(header: CanonicalJSON.encode(header), blob: blob)
}

@Test func verificationLocatesAChangedValue() throws {
    let trace = try StepTraceBundle.read(stepFixtures.appendingPathComponent("adam-init"))
    let step = trace.steps[1]
    var values = step.tensors["D1"]!.floats()
    let z1 = step.tensors["Z1"]!.floats()
    let index = z1.firstIndex { $0 > 0 }!
    values[index] *= 1.5
    let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
    var tensors = step.tensors
    tensors["D1"] = StepTensor(name: "D1", shape: step.tensors["D1"]!.shape, dtype: .float32, data: data)
    let changed = TrainingStep(index: step.index, epoch: step.epoch, batch: step.batch, globalStep: step.globalStep,
                               rows: step.rows, sourceRows: step.sourceRows, loss: step.loss, lossAfter: step.lossAfter,
                               optimizerT: step.optimizerT, tensors: tensors)
    let failed = Set(verifyTrainingStep(trace, changed).filter { $0.passed == false }.map(\.stage))
    #expect(failed == ["step 2.D1", "step 2.dW1", "step 2.db1"])
}

@Test func spreadEntriesMatchTheFormula() {
    #expect(spreadEntries(size: 30, count: 8) == [1, 5, 9, 13, 16, 20, 24, 28])
    #expect(spreadEntries(size: 3, count: 8) == [0, 1, 2])
}

@Test func neuronContributionsSumToTheObservedGradient() throws {
    for name in ["adam-init", "sgd-latest"] {
        let trace = try StepTraceBundle.read(stepFixtures.appendingPathComponent(name))
        for step in trace.steps {
            for layer in 1...trace.numLayers {
                for neuron in 0..<trace.layerSizes[layer] {
                    let g = neuronGradient(trace, step, layer: layer, neuron: neuron)
                    #expect(g.sumCheck.passed == true, "\(name) \(layer) \(neuron)")
                    #expect(g.contributions.count == step.size && g.fanIn == trace.layerSizes[layer - 1])
                    if g.weightGradient.contains(where: { $0 != 0 }) {
                        #expect(abs(g.shares.reduce(0, +) - 1) < 1e-4, "\(name) \(layer) \(neuron)")
                    }
                    // db_j is the sum of the neuron's errors.
                    #expect(abs(g.errors.reduce(0, +) - g.biasGradient) <= 1e-6 * max(1, abs(g.biasGradient)))
                }
            }
        }
    }
}

@Test func neuronContributionCheckFailsForAChangedGradient() throws {
    let trace = try StepTraceBundle.read(stepFixtures.appendingPathComponent("adam-init"))
    let step = trace.steps[0]
    var values = step.tensors["dW1"]!.floats()
    values[2 * 6 + 3] *= 1.01          // dW1[2, 3]
    var tensors = step.tensors
    tensors["dW1"] = StepTensor(name: "dW1", shape: [5, 6], dtype: .float32,
                                data: values.withUnsafeBufferPointer { Data(buffer: $0) })
    let changed = TrainingStep(index: step.index, epoch: step.epoch, batch: step.batch, globalStep: step.globalStep,
                               rows: step.rows, sourceRows: step.sourceRows, loss: step.loss, lossAfter: step.lossAfter,
                               optimizerT: step.optimizerT, tensors: tensors)
    #expect(neuronGradient(trace, changed, layer: 1, neuron: 3).sumCheck.passed == false)
    #expect(neuronGradient(trace, changed, layer: 1, neuron: 2).sumCheck.passed == true)
}

@Test func libraryListsStepTraces() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("steptrace-\(UUID().uuidString)")
    let folder = root.appendingPathComponent(StepTraceBundle.directoryName)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    for name in ["adam-init", "sgd-latest"] {
        try FileManager.default.copyItem(at: stepFixtures.appendingPathComponent(name), to: folder.appendingPathComponent(name))
    }
    try FileManager.default.createDirectory(at: folder.appendingPathComponent(".tmp-x"), withIntermediateDirectories: false)
    let list = StepTraceSummary.list(in: root)
    #expect(list.count == 2)
    let adam = list.first { $0.source == "init" }!
    #expect(adam.steps == 3 && adam.firstStep == 1 && adam.lastStep == 3 && adam.sourceEpoch == nil && adam.inRun)
    let sgd = list.first { $0.source == "latest" }!
    #expect(sgd.steps == 2 && sgd.sourceEpoch == 2)
}

@Test func batchPredictionsAndParameterStats() throws {
    let trace = try StepTraceBundle.read(stepFixtures.appendingPathComponent("adam-init"))
    let step = trace.steps[0]
    #expect(batchPredictions(trace, step).count == step.size)
    let stats = parameterStats(trace, step)
    #expect(stats.map(\.name) == ["W1", "b1", "W2", "b2", "W3", "b3"])
    #expect(stats.allSatisfy { $0.gradientNorm > 0 && $0.updateNorm > 0 })
}
