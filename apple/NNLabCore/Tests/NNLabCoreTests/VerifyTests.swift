import Foundation
import Testing
@testable import NNLabCore

private func close(_ a: Double?, _ b: Double?, relative: Double = 1e-9) -> Bool {
    switch (a, b) {
    case (nil, nil): return true
    case let (x?, y?): return x == y || abs(x - y) <= relative * max(abs(x), abs(y))
    default: return false
    }
}

private func fixtureModels() throws -> [String: (String, [Int], [String: [Float]])] {
    let export = try ModelExport.open(fixtures.appendingPathComponent("export"))
    let json = try JSONParser.parse(Data(contentsOf: fixtures.appendingPathComponent("derived/model.json")))
    var params: [String: [Float]] = [:]
    for (name, values) in json["params"]!.objectValue! { params[name] = values.arrayValue!.map { Float($0.doubleValue!) } }
    return ["traces": (export.modelId, export.layerSizes, export.params),
            "derived/traces": (json["model_id"]!.stringValue!, json["layer_sizes"]!.arrayValue!.map { Int($0.intValue!) }, params)]
}

@Test func verifyMatchesPythonOnFixtures() throws {
    let expected = try JSONParser.parse(Data(contentsOf: fixtures.appendingPathComponent("verify.json"))).objectValue!
    let models = try fixtureModels()
    #expect(expected.count == 4)
    for (key, checks) in expected {
        let folder = String(key[..<key.lastIndex(of: "/")!])
        let (id, sizes, params) = models[folder]!
        let trace = try TraceBundle.read(fixtures.appendingPathComponent(key))
        let got = try verifyTrace(trace, modelId: id, layerSizes: sizes, params: params)
        let want = checks.arrayValue!
        #expect(got.map(\.stage) == want.map { $0["stage"]!.stringValue! }, "\(key)")
        for (g, w) in zip(got, want) {
            let passed: Bool? = { if case let .bool(b)? = w["passed"] { return b }; return nil }()
            #expect(g.passed == passed, "\(key) \(g.stage)")
            #expect(close(g.maxError, w["max_error"]!.doubleValue), "\(key) \(g.stage) error \(String(describing: g.maxError))")
            #expect(close(g.bound, w["bound"]!.doubleValue), "\(key) \(g.stage) bound")
        }
    }
}

private func tampered(_ trace: InferenceTrace, _ id: String, index: Int, _ change: (Double) -> Double) throws -> InferenceTrace {
    var copy = trace
    let t = trace.tensors[id]!
    var values = t.doubles()
    values[index] = change(values[index])
    let data: Data
    switch t.dtype! {
    case .float32: data = values.map { Float($0).bitPattern.littleEndian }.withUnsafeBytes { Data($0) }
    case .int64: data = values.map { Int64($0).littleEndian }.withUnsafeBytes { Data($0) }
    default: fatalError("unsupported in this test")
    }
    copy.tensors[id] = try Tensor.observed(id, role: t.role, shape: t.shape!, dtype: t.dtype!, data: data)
    return copy
}

@Test func verifyDetectsChangedValues() throws {
    let (id, sizes, params) = try fixtureModels()["derived/traces"]!
    let expected = try JSONParser.parse(Data(contentsOf: fixtures.appendingPathComponent("verify.json"))).objectValue!
    let key = expected.keys.first { $0.hasPrefix("derived/") }!
    let trace = try TraceBundle.read(fixtures.appendingPathComponent(key))
    func failed(_ t: InferenceTrace) throws -> [String] {
        try verifyTrace(t, modelId: id, layerSizes: sizes, params: params).filter { $0.passed == false }.map(\.stage)
    }
    #expect(try failed(trace).isEmpty)
    #expect(try failed(tampered(trace, "z2", index: 4) { $0 + 0.01 }).contains("L2.linear"))
    #expect(try failed(tampered(trace, "a1", index: 7) { $0 + 1e-3 }).contains("L1.relu"))
    #expect(try failed(tampered(trace, "probabilities", index: 1) { $0 + 1e-3 }).contains("post.softmax"))
    #expect(try failed(tampered(trace, "prediction", index: 0) { Double((Int($0) + 1) % 3) }) == ["post.argmax"])
    #expect(throws: DerivedError.self) { try verifyTrace(trace, modelId: "x", layerSizes: sizes, params: params) }
}

@Test func floatToHalfRoundsToNearestEven() {
    for bits in 0...0xFFFF where (bits >> 10) & 0x1F != 31 {
        let h = UInt16(bits)
        #expect(floatToHalf(halfToFloat(h)) == h)
    }
    #if arch(arm64)
    var generator = SystemRandomNumberGenerator()
    for _ in 0..<200_000 {
        let f = Float(bitPattern: UInt32.random(in: 0...UInt32.max, using: &generator))
        guard f.isFinite else { continue }
        let expected = Float16(f).bitPattern
        #expect(floatToHalf(f) == expected, "\(f)")
    }
    // exact ties: 1 + 2^-11 rounds to 1 (even), 1 + 3·2^-11 rounds up
    #expect(floatToHalf(1 + 0x1p-11) == Float16(1).bitPattern)
    #expect(floatToHalf(1 + 3 * 0x1p-11) == Float16(1 + 0x1p-9).bitPattern)
    #endif
    #expect(floatToHalf(70000) == 0x7C00)
    #expect(floatToHalf(-0.0) == 0x8000)
}

@Test func compareTracesFindsTheLargestDifference() throws {
    let expected = try JSONParser.parse(Data(contentsOf: fixtures.appendingPathComponent("verify.json"))).objectValue!
    let key = expected.keys.first { $0.hasPrefix("derived/") }!
    let trace = try TraceBundle.read(fixtures.appendingPathComponent(key))
    let changed = try tampered(trace, "z2", index: 9 + 4) { $0 + 0.25 }
    let diff = compareTraces(trace, rowA: 1, changed, rowB: 1, tensors: ["z1", "z2", "missing"])
    #expect(diff.map(\.tensor) == ["z1", "z2"])
    #expect(diff[0].maxAbs == 0)
    #expect(abs(diff[1].maxAbs - 0.25) < 1e-6 && diff[1].at == 4 && diff[1].count == 9)
}
