// Strict JSON values, a strict parser, and the canonical encoder shared with Python.
//
// Canonical form = Python's json.dumps(sort_keys=True, separators=(",", ":"),
// ensure_ascii=True, allow_nan=False): keys sorted by code point, no whitespace,
// non-ASCII escaped as \uXXXX, floats written as Python's repr (shortest round-trip
// digits; scientific notation when the exponent is < -4 or >= 16), integers plain.
// Numbers with ".", "e" or "E" parse as floats, others as integers, as in Python.

import Foundation

public enum JSONValue: Equatable, Sendable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public subscript(key: String) -> JSONValue? {
        if case let .object(o) = self { return o[key] }
        return nil
    }

    public var stringValue: String? { if case let .string(s) = self { return s }; return nil }
    public var intValue: Int? { if case let .int(i) = self { return Int(i) }; return nil }
    public var boolValue: Bool? { if case let .bool(b) = self { return b }; return nil }
    public var arrayValue: [JSONValue]? { if case let .array(a) = self { return a }; return nil }
    public var objectValue: [String: JSONValue]? { if case let .object(o) = self { return o }; return nil }
    public var isNull: Bool { self == .null }
    /// A number as Double (integers included).
    public var doubleValue: Double? {
        switch self {
        case let .double(d): return d
        case let .int(i): return Double(i)
        default: return nil
        }
    }

    /// Python's equality: 2 == 2.0 for numbers.
    public func pythonEquals(_ other: JSONValue) -> Bool {
        switch (self, other) {
        case let (.int(a), .double(b)), let (.double(b), .int(a)): return Double(a) == b
        case let (.array(a), .array(b)):
            return a.count == b.count && zip(a, b).allSatisfy { $0.pythonEquals($1) }
        case let (.object(a), .object(b)):
            return a.count == b.count && a.allSatisfy { key, value in
                b[key].map { value.pythonEquals($0) } ?? false
            }
        default: return self == other
        }
    }
}

public struct JSONError: Error, CustomStringConvertible {
    public let description: String
    init(_ message: String) { description = message }
}

// MARK: - canonical encoding

public enum CanonicalJSON {
    public static func encode(_ value: JSONValue) throws -> Data {
        var out = ""
        try write(value, into: &out)
        return Data(out.utf8)
    }

    public static func encodeString(_ value: JSONValue) throws -> String {
        var out = ""
        try write(value, into: &out)
        return out
    }

    static func write(_ value: JSONValue, into out: inout String) throws {
        switch value {
        case .null: out += "null"
        case let .bool(b): out += b ? "true" : "false"
        case let .int(i): out += String(i)
        case let .double(d): out += try pythonRepr(d)
        case let .string(s): writeString(s, into: &out)
        case let .array(items):
            out += "["
            for (i, item) in items.enumerated() {
                if i > 0 { out += "," }
                try write(item, into: &out)
            }
            out += "]"
        case let .object(members):
            out += "{"
            for (i, key) in sortedKeys(members.keys).enumerated() {
                if i > 0 { out += "," }
                writeString(key, into: &out)
                out += ":"
                try write(members[key]!, into: &out)
            }
            out += "}"
        }
    }

    /// Keys in Python's order: by Unicode code point.
    public static func sortedKeys<S: Sequence>(_ keys: S) -> [String] where S.Element == String {
        keys.sorted { a, b in
            a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars) { $0.value < $1.value }
        }
    }

    static func writeString(_ s: String, into out: inout String) {
        out += "\""
        for scalar in s.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 || scalar.value > 0x7E {
                    if scalar.value > 0xFFFF {
                        let v = scalar.value - 0x10000
                        out += hex4(0xD800 + (v >> 10)) + hex4(0xDC00 + (v & 0x3FF))
                    } else {
                        out += hex4(scalar.value)
                    }
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
    }

    static func hex4(_ v: UInt32) -> String {
        let h = String(v, radix: 16)
        return "\\u" + String(repeating: "0", count: 4 - h.count) + h
    }

    /// Python's repr of a finite double.
    public static func pythonRepr(_ d: Double) throws -> String {
        guard d.isFinite else { throw JSONError("non-finite number \(d) is not allowed") }
        if d == 0 { return d.sign == .minus ? "-0.0" : "0.0" }
        // Shortest round-trip digits from Swift, then laid out as Python does.
        var text = "\(d.magnitude)"
        var exponent = 0
        if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            exponent = Int(text[text.index(after: e)...])!
            text = String(text[..<e])
        }
        let point = text.firstIndex(of: ".") ?? text.endIndex
        var digits = text.replacingOccurrences(of: ".", with: "")
        var decpt = text.distance(from: text.startIndex, to: point) + exponent
        while digits.hasPrefix("0") && digits.count > 1 { digits.removeFirst(); decpt -= 1 }
        while digits.hasSuffix("0") && digits.count > 1 { digits.removeLast() }
        let k = digits.count
        let e10 = decpt - 1
        var result: String
        if -4 <= e10 && e10 < 16 {
            if decpt <= 0 {
                result = "0." + String(repeating: "0", count: -decpt) + digits
            } else if decpt >= k {
                result = digits + String(repeating: "0", count: decpt - k) + ".0"
            } else {
                let i = digits.index(digits.startIndex, offsetBy: decpt)
                result = digits[..<i] + "." + digits[i...]
            }
        } else {
            let first = String(digits.first!)
            let rest = digits.dropFirst()
            let magnitude = abs(e10)
            result = first + (rest.isEmpty ? "" : "." + rest) + "e" + (e10 < 0 ? "-" : "+")
                + (magnitude < 10 ? "0" : "") + String(magnitude)
        }
        return d.sign == .minus ? "-" + result : result
    }
}

// MARK: - strict parsing

public enum JSONParser {
    public static func parse(_ data: Data) throws -> JSONValue {
        var parser = Parser(bytes: Array(data))
        parser.skipWhitespace()
        let value = try parser.value(depth: 0)
        parser.skipWhitespace()
        guard parser.index == parser.bytes.count else { throw JSONError("trailing data after JSON") }
        return value
    }

    struct Parser {
        let bytes: [UInt8]
        var index = 0

        mutating func skipWhitespace() {
            while index < bytes.count, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[index]) { index += 1 }
        }

        func peek() -> UInt8? { index < bytes.count ? bytes[index] : nil }

        mutating func expect(_ literal: String) throws {
            for byte in literal.utf8 {
                guard peek() == byte else { throw JSONError("invalid literal at byte \(index)") }
                index += 1
            }
        }

        mutating func value(depth: Int) throws -> JSONValue {
            guard depth < 64 else { throw JSONError("JSON nested too deeply") }
            guard let c = peek() else { throw JSONError("unexpected end of JSON") }
            switch c {
            case UInt8(ascii: "n"): try expect("null"); return .null
            case UInt8(ascii: "t"): try expect("true"); return .bool(true)
            case UInt8(ascii: "f"): try expect("false"); return .bool(false)
            case UInt8(ascii: "\""): return .string(try string())
            case UInt8(ascii: "["):
                index += 1
                var items: [JSONValue] = []
                skipWhitespace()
                if peek() == UInt8(ascii: "]") { index += 1; return .array(items) }
                while true {
                    skipWhitespace()
                    items.append(try value(depth: depth + 1))
                    skipWhitespace()
                    guard let next = peek() else { throw JSONError("unterminated array") }
                    index += 1
                    if next == UInt8(ascii: "]") { return .array(items) }
                    guard next == UInt8(ascii: ",") else { throw JSONError("expected , or ] at byte \(index)") }
                }
            case UInt8(ascii: "{"):
                index += 1
                var members: [String: JSONValue] = [:]
                skipWhitespace()
                if peek() == UInt8(ascii: "}") { index += 1; return .object(members) }
                while true {
                    skipWhitespace()
                    guard peek() == UInt8(ascii: "\"") else { throw JSONError("expected a key at byte \(index)") }
                    let key = try string()
                    skipWhitespace()
                    try expect(":")
                    skipWhitespace()
                    guard members[key] == nil else { throw JSONError("duplicate key \(key)") }
                    members[key] = try value(depth: depth + 1)
                    skipWhitespace()
                    guard let next = peek() else { throw JSONError("unterminated object") }
                    index += 1
                    if next == UInt8(ascii: "}") { return .object(members) }
                    guard next == UInt8(ascii: ",") else { throw JSONError("expected , or } at byte \(index)") }
                }
            default: return try number()
            }
        }

        mutating func number() throws -> JSONValue {
            let start = index
            var isFloat = false
            while let c = peek(), (c >= 0x30 && c <= 0x39) || [0x2B, 0x2D, 0x2E, 0x45, 0x65].contains(c) {
                if [0x2E, 0x45, 0x65].contains(c) { isFloat = true }
                index += 1
            }
            let text = String(decoding: bytes[start..<index], as: UTF8.self)
            guard !text.isEmpty else { throw JSONError("unexpected character at byte \(start)") }
            let pattern = #"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$"#
            guard text.range(of: pattern, options: .regularExpression) != nil else {
                throw JSONError("invalid number \(text)")
            }
            if isFloat {
                guard let d = Double(text), d.isFinite else { throw JSONError("invalid number \(text)") }
                return .double(d)
            }
            guard let i = Int64(text) else { throw JSONError("integer out of range: \(text)") }
            return .int(i)
        }

        mutating func string() throws -> String {
            index += 1  // opening quote
            var scalars = String.UnicodeScalarView()
            var raw: [UInt8] = []
            func flush() throws {
                if raw.isEmpty { return }
                guard let s = String(bytes: raw, encoding: .utf8) else { throw JSONError("invalid UTF-8") }
                scalars.append(contentsOf: s.unicodeScalars)
                raw.removeAll()
            }
            while true {
                guard let c = peek() else { throw JSONError("unterminated string") }
                index += 1
                if c == UInt8(ascii: "\"") { try flush(); return String(scalars) }
                if c < 0x20 { throw JSONError("control character in string") }
                if c != UInt8(ascii: "\\") { raw.append(c); continue }
                try flush()
                guard let e = peek() else { throw JSONError("unterminated escape") }
                index += 1
                switch e {
                case UInt8(ascii: "\""): scalars.append("\"")
                case UInt8(ascii: "\\"): scalars.append("\\")
                case UInt8(ascii: "/"): scalars.append("/")
                case UInt8(ascii: "b"): scalars.append("\u{08}")
                case UInt8(ascii: "f"): scalars.append("\u{0C}")
                case UInt8(ascii: "n"): scalars.append("\n")
                case UInt8(ascii: "r"): scalars.append("\r")
                case UInt8(ascii: "t"): scalars.append("\t")
                case UInt8(ascii: "u"):
                    var code = try hex()
                    if (0xD800..<0xDC00).contains(code) {
                        try expect("\\u")
                        let low = try hex()
                        guard (0xDC00..<0xE000).contains(low) else { throw JSONError("invalid surrogate pair") }
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    }
                    guard let scalar = Unicode.Scalar(code) else { throw JSONError("invalid \\u escape") }
                    scalars.append(scalar)
                default: throw JSONError("invalid escape")
                }
            }
        }

        mutating func hex() throws -> UInt32 {
            guard index + 4 <= bytes.count,
                  let v = UInt32(String(decoding: bytes[index..<index + 4], as: UTF8.self), radix: 16)
            else { throw JSONError("invalid \\u escape") }
            index += 4
            return v
        }
    }
}
