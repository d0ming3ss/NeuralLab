import Foundation
import Testing
@testable import NNLabCore

let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")

@Test func floatsAreWrittenAsPythonRepr() throws {
    let lines = try String(contentsOf: fixtures.appendingPathComponent("float_repr.txt"), encoding: .utf8)
        .split(separator: "\n")
    var mismatches: [String] = []
    for line in lines {
        let parts = line.split(separator: " ")
        let value = Double(bitPattern: UInt64(parts[0], radix: 16)!)
        let repr = try CanonicalJSON.pythonRepr(value)
        if repr != parts[1] { mismatches.append("\(parts[1]) -> \(repr)") }
    }
    #expect(lines.count > 5000)
    #expect(mismatches.isEmpty, "\(mismatches.prefix(10))")
}

@Test func canonicalEncodingMatchesPython() throws {
    let value = JSONValue.object([
        "b": .array([.int(1), .double(2.5), .null, .bool(true)]),
        "a": .string("zażółć \"q\" \\ \n\u{1F600}/\u{7F}"),
        "Z": .double(1e-7),
    ])
    let text = try CanonicalJSON.encodeString(value)
    #expect(text == #"{"Z":1e-07,"a":"za\u017c\u00f3\u0142\u0107 \"q\" \\ \n\ud83d\ude00/\u007f","b":[1,2.5,null,true]}"#)
    #expect(try JSONParser.parse(Data(text.utf8)) == value)
}

@Test func parserIsStrict() throws {
    for bad in ["{\"a\":1,\"a\":2}", "[1,]", "01", "NaN", "{\"a\":1} x", "\"\u{01}\"", "1.", "-", "[1 2]"] {
        #expect(throws: JSONError.self) { try JSONParser.parse(Data(bad.utf8)) }
    }
    #expect(try JSONParser.parse(Data("[1, 1.0, 1e2]".utf8)) == .array([.int(1), .double(1), .double(100)]))
}
