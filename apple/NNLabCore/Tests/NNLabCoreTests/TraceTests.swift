import Foundation
import Testing
@testable import NNLabCore

let pythonTraces: [URL] = try! FileManager.default
    .contentsOfDirectory(at: fixtures.appendingPathComponent("traces"), includingPropertiesForKeys: nil)
    .filter { !$0.lastPathComponent.hasPrefix(".") }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }

func copyBundle(_ bundle: URL) throws -> URL {
    let target = FileManager.default.temporaryDirectory.appendingPathComponent("nnlab-\(UUID().uuidString)")
    try FileManager.default.copyItem(at: bundle, to: target)
    return target
}

@Test func pythonTracesReadAndReencodeByteForByte() throws {
    #expect(pythonTraces.count == 3)
    for bundle in pythonTraces {
        let trace = try TraceBundle.read(bundle)
        let (header, blob) = try TraceBundle.encode(trace)
        #expect(header == (try Data(contentsOf: bundle.appendingPathComponent("trace.json"))))
        #expect(blob == (try Data(contentsOf: bundle.appendingPathComponent("tensors.bin"))))
        #expect(trace.complete)
        #expect(trace.tensors["W1"]?.availability == .parameter && trace.tensors["W1"]?.data == nil)
        #expect(trace.stages.map(\.id).first == "input" && trace.stages.map(\.id).last == "post.argmax")
    }
}

@Test func tamperedBundlesAreRejected() throws {
    let bundle = try copyBundle(pythonTraces[1])
    defer { try? FileManager.default.removeItem(at: bundle) }
    let headerURL = bundle.appendingPathComponent("trace.json"), blobURL = bundle.appendingPathComponent("tensors.bin")
    let header = try Data(contentsOf: headerURL), blob = try Data(contentsOf: blobURL)

    var flipped = blob
    flipped[flipped.count - 1] ^= 1
    #expect(throws: TraceError.self) { try TraceBundle.decode(header: header, blob: flipped) }
    #expect(throws: TraceError.self) { try TraceBundle.decode(header: header, blob: blob + Data([0])) }

    var spaced = header
    spaced.insert(UInt8(ascii: " "), at: 1)
    #expect(throws: TraceError.self) { try TraceBundle.decode(header: spaced, blob: blob) }

    // A summary that does not match the data, written in canonical form.
    var root = try JSONParser.parse(header)
    guard case var .object(top) = root, case var .object(tensors) = top["tensors"]!,
          case var .object(z1) = tensors["z1"]!, case var .object(summary) = z1["summary"]! else {
        Issue.record("unexpected trace layout"); return
    }
    summary["positive"] = .int(Int64(summary["positive"]!.intValue ?? 0) + 1)
    z1["summary"] = .object(summary); tensors["z1"] = .object(z1); top["tensors"] = .object(tensors)
    root = .object(top)
    #expect(throws: TraceError.self) { try TraceBundle.decode(header: try CanonicalJSON.encode(root), blob: blob) }
}

@Test func writeRefusesToReplaceAndRoundTrips() throws {
    let trace = try TraceBundle.read(pythonTraces[2])
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("nnlab-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: directory) }
    let written = try TraceBundle.write(trace, to: directory)
    #expect(try TraceBundle.encode(TraceBundle.read(written)).header == (try TraceBundle.encode(trace)).header)
    #expect(throws: TraceError.self) { try TraceBundle.write(trace, to: directory) }
    let leftovers = try FileManager.default.contentsOfDirectory(atPath: directory.path)
    #expect(leftovers == [trace.traceId])
}

@Test func summariesMatchNumpy() throws {
    // NumPy's pairwise sum differs from a running sum for long inputs; reading the
    // Python traces already compares every summary. This pins the algorithm directly.
    let values: [Double] = (0..<1000).map { i in Double(i % 7) * 0.1 + 1e-9 * Double(i) }
    let pairwise = values.withUnsafeBufferPointer { numpyPairwiseSum($0) }
    #expect(pairwise == 299.70049950000003)
    #expect(summarize(data: floatData([1, -2, .infinity]), dtype: .float32) == .object(["nonfinite": .int(1)]))
}

@Test func preprocessingParsesTraceAndFlatForms() throws {
    let step = try PreprocessStep(json: .object(["name": .string("normalize"),
                                                 "params": .object(["mean": .double(0.5), "std": .double(0.25)])]))
    #expect(step == .normalize(mean: 0.5, std: 0.25))
    #expect(throws: TraceError.self) { try PreprocessStep(json: .object(["name": .string("normalize")])) }
    #expect(throws: TraceError.self) { try PreprocessStep(json: .object(["name": .string("blur")])) }
}

@Test func halfPrecisionConversionIsExact() {
    for bits in stride(from: 0, through: 0xFFFF, by: 1) {
        let half = UInt16(bits)
        let exponent = (half >> 10) & 0x1F
        let expected = Float(Float16(bitPattern: half))
        let got = halfToFloat(half)
        if exponent == 31 && half & 0x3FF != 0 { #expect(got.isNaN) } else { #expect(got.bitPattern == expected.bitPattern) }
    }
}
