import Foundation
import Testing
@testable import NNLabCore

private let derivedFixtures = fixtures.appendingPathComponent("derived")

private func derivedModel() throws -> (modelId: String, sizes: [Int], params: [String: [Float]]) {
    let json = try JSONParser.parse(Data(contentsOf: derivedFixtures.appendingPathComponent("model.json")))
    let sizes = json["layer_sizes"]!.arrayValue!.map { Int($0.intValue!) }
    var params: [String: [Float]] = [:]
    for (name, values) in json["params"]!.objectValue! {
        params[name] = values.arrayValue!.map { Float($0.doubleValue!) }
    }
    return (json["model_id"]!.stringValue!, sizes, params)
}

@Test func contributionsEqualPythonBitForBit() throws {
    let model = try derivedModel()
    let expected = try JSONParser.parse(Data(contentsOf: derivedFixtures.appendingPathComponent("expected.json")))
    let trace = try TraceBundle.read(derivedFixtures.appendingPathComponent("traces")
        .appendingPathComponent(expected["trace"]!.stringValue!))
    let cases = expected["cases"]!.arrayValue!
    #expect(cases.count == 7)
    for c in cases {
        let layer = Int(c["layer"]!.intValue!), neuron = Int(c["neuron"]!.intValue!), sample = Int(c["sample"]!.intValue!)
        let got = try neuronContributions(trace: trace, modelId: model.modelId, layerSizes: model.sizes,
                                          params: model.params, layer: layer, neuron: neuron, sample: sample)
        let values = c["values"]!.arrayValue!.map { $0.doubleValue! }
        #expect(got.values.map(\.bitPattern) == values.map(\.bitPattern), "values L\(layer) n\(neuron)")
        #expect(got.bias.bitPattern == c["bias"]!.doubleValue!.bitPattern)
        #expect(got.observed.bitPattern == c["observed"]!.doubleValue!.bitPattern)
        #expect(got.residual.bitPattern == c["residual"]!.doubleValue!.bitPattern, "residual L\(layer) n\(neuron)")
        #expect(got.id == c["id"]!.stringValue!)
        #expect(got.formula == c["formula"]!.stringValue!)
    }
}

@Test func contributionsRejectWrongModelAndRanges() throws {
    let model = try derivedModel()
    let expected = try JSONParser.parse(Data(contentsOf: derivedFixtures.appendingPathComponent("expected.json")))
    let trace = try TraceBundle.read(derivedFixtures.appendingPathComponent("traces")
        .appendingPathComponent(expected["trace"]!.stringValue!))
    func attempt(_ id: String = model.modelId, layer: Int = 1, neuron: Int = 0, sample: Int = 0) throws {
        _ = try neuronContributions(trace: trace, modelId: id, layerSizes: model.sizes, params: model.params,
                                    layer: layer, neuron: neuron, sample: sample)
    }
    #expect(throws: DerivedError.self) { try attempt("sha256:" + String(repeating: "0", count: 64)) }
    #expect(throws: DerivedError.self) { try attempt(layer: 0) }
    #expect(throws: DerivedError.self) { try attempt(layer: 4) }
    #expect(throws: DerivedError.self) { try attempt(neuron: 140) }
    #expect(throws: DerivedError.self) { try attempt(layer: 3, neuron: 3) }
    #expect(throws: DerivedError.self) { try attempt(sample: 3) }
    #expect(throws: Never.self) { try attempt(layer: 3, neuron: 2, sample: 2) }
}

@Test func rankingIsByMagnitudeThenIndex() {
    let c = Contributions(layer: 1, neuron: 0, sample: 0, values: [0.5, -2, 2, 0, -0.5], bias: 0, observed: 0, residual: 0)
    #expect(c.ranked() == [1, 2, 0, 4, 3])
}

@Test func layerValuesReadTheTraceRows() throws {
    let expected = try JSONParser.parse(Data(contentsOf: derivedFixtures.appendingPathComponent("expected.json")))
    let trace = try TraceBundle.read(derivedFixtures.appendingPathComponent("traces")
        .appendingPathComponent(expected["trace"]!.stringValue!))
    let layers = layerValues(trace: trace, numLayers: 3, sample: 1)
    #expect(layers.map(\.layer) == [1, 2, 3])
    #expect(layers.map(\.z.count) == [140, 9, 3])
    #expect(layers[0].a?.count == 140 && layers[2].a == nil)
    let z2 = trace.tensors["z2"]!.doubles()
    #expect(layers[1].z == Array(z2[9..<18]))
    #expect(layers[0].a!.allSatisfy { $0 >= 0 })
}
