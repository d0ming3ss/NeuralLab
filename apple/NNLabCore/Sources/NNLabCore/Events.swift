import Foundation

// A strict reader of a training run's events.jsonl: the Swift counterpart of
// `nnlab.training.events.read_events`. Every rule of the Python reader is checked: the
// envelope keys, schema 1, run_id and time formats, the payload keys and value checks
// of every event type, accuracy = correct / samples, the 32-level nesting limit, the
// user-path guard on strings, and the order of events (check_order). Any bad line
// fails the read with its line number; no line is skipped.

public enum EventType: String, Sendable, CaseIterable {
    case runStarted = "run_started"
    case runResumed = "run_resumed"
    case epochStarted = "epoch_started"
    case batchCompleted = "batch_completed"
    case validationCompleted = "validation_completed"
    case epochCompleted = "epoch_completed"
    case checkpointSaved = "checkpoint_saved"
    case earlyStoppingTriggered = "early_stopping_triggered"
    case trainingCompleted = "training_completed"
    case trainingInterrupted = "training_interrupted"
    case trainingFailed = "training_failed"

    public var isTerminal: Bool {
        self == .trainingCompleted || self == .trainingInterrupted || self == .trainingFailed
    }
}

public struct EventError: Error, CustomStringConvertible, Equatable {
    /// 1-based line of the log, when the error belongs to one.
    public let line: Int?
    public let message: String
    public init(_ message: String, line: Int? = nil) { self.message = message; self.line = line }
    public var description: String { line.map { "line \($0): \(message)" } ?? message }
}

/// One validated event.
public struct RunEvent: Sendable {
    public let schema: Int
    public let runId: String
    public let session: Int
    public let seq: Int
    public let time: String
    public let elapsedS: Double
    public let type: EventType
    public let data: [String: JSONValue]

    public subscript(key: String) -> JSONValue? { data[key] }
    public func int(_ key: String) -> Int? { data[key]?.intValue.map { Int($0) } }
    public func double(_ key: String) -> Double? { data[key].flatMap(eventNumber) }
}

// MARK: - value checks

private let intMax = Int64.max
private let maxDepth = 32

private indirect enum Check: Sendable {
    case object            // any JSON object (nesting and string checks)
    case integer(Int64)    // minimum
    case number, duration, positive, boolean
    case text, string, names, relativePath, fingerprint
    case choice([String])
    case optional(Check)
    case fields([String: Check])

    static let count = Check.integer(0)
    static let ordinal = Check.integer(1)
}

func eventNumber(_ value: JSONValue) -> Double? {
    switch value {
    case let .int(i): return Double(i)
    case let .double(d): return d
    default: return nil
    }
}

/// Python's `str.isspace` (the `\s` of a str pattern).
private func isPythonSpace(_ s: Unicode.Scalar) -> Bool {
    switch s.value {
    case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000:
        return true
    default:
        return false
    }
}

/// Python's `\w` in a str pattern: `str.isalnum()` or "_".
private func isPythonWord(_ s: Unicode.Scalar) -> Bool {
    if s == "_" { return true }
    switch s.properties.generalCategory {
    case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
    default: return s.properties.numericType != nil
    }
}

private func isASCIILetter(_ s: Unicode.Scalar) -> Bool {
    (0x41...0x5A).contains(s.value) || (0x61...0x7A).contains(s.value)
}

private func isASCIIAlnum(_ s: Unicode.Scalar) -> Bool {
    isASCIILetter(s) || (0x30...0x39).contains(s.value)
}

/// Whether `text` holds what `nnlab.training.events._USER_PATH` finds: a string that
/// starts as an absolute path, a file URL, a home, temporary or volume path, a "~/"
/// path, or a Windows drive path. Only where a match starts matters for "is there one".
public func containsUserPath(_ text: String) -> Bool {
    let s = Array(text.unicodeScalars)
    func has(_ literal: String, at i: Int) -> Bool {
        let l = Array(literal.unicodeScalars)
        return i + l.count <= s.count && Array(s[i..<(i + l.count)]) == l
    }
    if s.count >= 2, s[0] == "/", s[1] != "/", !isPythonSpace(s[1]) { return true }
    let roots = ["Users", "home", "root", "Volumes", "private", "tmp", "var/folders"]
    for i in s.indices {
        if has("file://", at: i) { return true }
        let before = i > 0 ? s[i - 1] : nil
        if before.map({ !(isPythonWord($0) || $0 == "." || $0 == "-") }) ?? true {
            if s[i] == "/", roots.contains(where: { has("/\($0)/", at: i) }) { return true }
            if s[i] == "~" {
                var j = i + 1
                if j < s.count, isASCIILetter(s[j]) || s[j] == "_" {
                    j += 1
                    while j < s.count, isPythonWord(s[j]) || s[j] == "." || s[j] == "-" { j += 1 }
                }
                if j < s.count, s[j] == "/" { return true }
            }
        }
        if before.map({ !isASCIIAlnum($0) }) ?? true, i + 2 < s.count,
           isASCIILetter(s[i]), s[i + 1] == ":", s[i + 2] == "\\" { return true }
    }
    return false
}

private func string(_ value: JSONValue?, _ name: String) throws -> String {
    guard case let .string(s)? = value else { throw EventError("\(name) must be a string") }
    // Swift strings are valid Unicode; the parser rejects lone surrogates.
    if containsUserPath(s) { throw EventError("\(name) contains a user-specific or absolute path") }
    return s
}

private func jsonValue(_ value: JSONValue, _ name: String, depth: Int) throws {
    guard depth <= maxDepth else {
        throw EventError("\(name) is nested more than \(maxDepth) levels deep (or is cyclic)")
    }
    switch value {
    case .null, .bool, .int, .double: return
    case .string: _ = try string(value, name)
    case let .object(members):
        for (key, item) in members {
            _ = try string(.string(key), "a key of \(name)")
            try jsonValue(item, "\(name).\(key)", depth: depth + 1)
        }
    case let .array(items):
        for (i, item) in items.enumerated() { try jsonValue(item, "\(name)[\(i)]", depth: depth + 1) }
    }
}

private func apply(_ check: Check, _ value: JSONValue?, _ name: String) throws {
    switch check {
    case .object:
        guard case .object? = value else { throw EventError("\(name) must be an object") }
        try jsonValue(value!, name, depth: 0)
    case let .integer(minimum):
        guard case let .int(i)? = value else { throw EventError("\(name) must be an integer") }
        guard i >= minimum, i <= intMax else { throw EventError("\(name) must be in [\(minimum), \(intMax)], got \(i)") }
    case .number, .duration, .positive:
        guard let v = value.flatMap(eventNumber) else { throw EventError("\(name) must be a number") }
        guard v.isFinite else { throw EventError("\(name) must be finite") }
        if case .duration = check, v < 0 { throw EventError("\(name) must be >= 0") }
        if case .positive = check, v <= 0 { throw EventError("\(name) must be > 0") }
    case .boolean:
        guard case .bool? = value else { throw EventError("\(name) must be true or false") }
    case .text:
        if try string(value, name).isEmpty { throw EventError("\(name) must not be empty") }
    case .string:
        _ = try string(value, name)
    case .names:
        guard case let .array(items)? = value else { throw EventError("\(name) must be a list") }
        for (i, item) in items.enumerated() { try apply(.text, item, "\(name)[\(i)]") }
    case .relativePath:
        try apply(.text, value, name)
        let path = try string(value, name)
        if path.hasPrefix("/") || path.hasPrefix("~") || path.contains("\\")
            || path.split(separator: "/", omittingEmptySubsequences: false).contains("..") {
            throw EventError("\(name) must be a path relative to the run directory")
        }
    case .fingerprint:
        guard case let .string(s)? = value, s.count == 71, s.hasPrefix("sha256:"),
              s.dropFirst(7).allSatisfy({ ("0"..."9").contains($0) || ("a"..."f").contains($0) })
        else { throw EventError("\(name) must be 'sha256:' and 64 hex digits") }
    case let .choice(choices):
        guard case let .string(s)? = value, choices.contains(s) else {
            throw EventError("\(name) must be one of \(choices)")
        }
    case let .optional(inner):
        if case .null? = value { return }
        try apply(inner, value, name)
    case let .fields(schema):
        guard case let .object(members)? = value else { throw EventError("\(name) must be an object") }
        try fields(members, name, schema)
    }
}

private func fields(_ members: [String: JSONValue], _ name: String, _ schema: [String: Check]) throws {
    let missing = Set(schema.keys).subtracting(members.keys), unknown = Set(members.keys).subtracting(schema.keys)
    if !missing.isEmpty || !unknown.isEmpty {
        throw EventError("\(name): missing key(s) \(missing.sorted()), unknown key(s) \(unknown.sorted())")
    }
    for key in schema.keys.sorted() { try apply(schema[key]!, members[key], "\(name).\(key)") }
}

private let payloadSchemas: [EventType: [String: Check]] = [
    .runStarted: [
        "config": .object, "seeds": .object, "environment": .object, "backend": .object,
        "dataset": .fields(["fingerprint": .fingerprint,
                            "sizes": .fields(["train": .ordinal, "val": .ordinal, "test": .ordinal])]),
    ],
    .runResumed: ["from_epoch": .count, "checkpoint": .relativePath],
    .epochStarted: ["epoch": .ordinal, "num_batches": .ordinal],
    .batchCompleted: [
        "epoch": .ordinal, "batch": .ordinal, "step": .ordinal, "size": .ordinal, "loss": .number,
        "correct": .count, "accuracy": .number, "learning_rate": .positive, "samples_seen": .ordinal,
    ],
    .validationCompleted: [
        "split": .choice(["val"]), "epoch": .count, "loss": .number, "correct": .count, "samples": .ordinal,
        "duration_s": .duration, "accuracy": .number, "improved": .boolean, "best_epoch": .optional(.ordinal),
        "best_value": .optional(.number), "bad_rounds": .count,
    ],
    .epochCompleted: [
        "epoch": .ordinal, "loss": .number, "correct": .count, "samples": .ordinal, "batches": .ordinal,
        "duration_s": .duration, "learning_rate": .positive, "accuracy": .number,
        "samples_per_s": .optional(.duration),
    ],
    .checkpointSaved: [
        "kind": .choice(["latest", "best"]), "epoch": .ordinal, "path": .relativePath, "bytes": .ordinal,
        "duration_s": .duration,
    ],
    .earlyStoppingTriggered: ["epoch": .ordinal, "best_epoch": .ordinal, "best_value": .number, "patience": .ordinal],
    .trainingCompleted: [
        "status": .choice(["completed", "early_stopped"]), "epochs_completed": .count,
        "best_epoch": .optional(.ordinal), "best_value": .optional(.number), "total_duration_s": .duration,
    ],
    .trainingInterrupted: [
        "epoch": .count, "step": .count, "last_checkpoint_epoch": .optional(.ordinal), "abort": .boolean,
    ],
    .trainingFailed: [
        "error_type": .text, "message": .string, "phase": .choice(["train", "validate", "checkpoint"]),
        "quantity": .optional(.text), "names": .names, "epoch": .count, "step": .count,
        "last_checkpoint_epoch": .optional(.ordinal),
    ],
]

private func validatePayload(_ type: EventType, _ value: JSONValue?) throws -> [String: JSONValue] {
    guard case let .object(data)? = value else { throw EventError("data must be an object") }
    try fields(data, "data", payloadSchemas[type]!)
    let samplesKey: String? = [.batchCompleted: "size", .epochCompleted: "samples",
                               .validationCompleted: "samples"][type]
    if let samplesKey, case let .int(correct)? = data["correct"], case let .int(samples)? = data[samplesKey] {
        if correct > samples { throw EventError("data.correct (\(correct)) exceeds data.\(samplesKey) (\(samples))") }
        if eventNumber(data["accuracy"]!) != Double(correct) / Double(samples) {
            throw EventError("data.accuracy must equal data.correct / data.\(samplesKey)")
        }
    }
    return data
}

private func isRunId(_ s: String) -> Bool {
    let u = Array(s.unicodeScalars)
    guard (1...128).contains(u.count), isASCIIAlnum(u[0]) else { return false }
    return u.dropFirst().allSatisfy { isASCIIAlnum($0) || $0 == "." || $0 == "_" || $0 == "-" }
}

/// "YYYY-MM-DDTHH:MM:SS.mmmZ" naming a real moment (Python's fromisoformat).
func isEventTimestamp(_ s: String) -> Bool {
    let u = Array(s.utf8)
    guard u.count == 24 else { return false }
    let digits = [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 22]
    let fixed: [Int: UInt8] = [4: 0x2D, 7: 0x2D, 10: 0x54, 13: 0x3A, 16: 0x3A, 19: 0x2E, 23: 0x5A]
    guard digits.allSatisfy({ (0x30...0x39).contains(u[$0]) }), fixed.allSatisfy({ u[$0.key] == $0.value }) else {
        return false
    }
    func number(_ a: Int, _ b: Int) -> Int { u[a..<b].reduce(0) { $0 * 10 + Int($1 - 0x30) } }
    let year = number(0, 4), month = number(5, 7), day = number(8, 10)
    guard year >= 1, (1...12).contains(month), number(11, 13) < 24, number(14, 16) < 60, number(17, 19) < 60 else {
        return false
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
    let days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return (1...days).contains(day)
}

private let envelope: Set<String> = ["schema", "run_id", "session", "seq", "time", "elapsed_s", "type", "data"]

extension RunEvent {
    /// Parse and fully validate one line (without its newline).
    public static func parse(_ line: Data) throws -> RunEvent {
        guard String(data: line, encoding: .utf8) != nil else { throw EventError("not valid UTF-8") }
        let value: JSONValue
        do { value = try JSONParser.parse(line) } catch {
            if let e = error as? JSONError, e.description.hasPrefix("duplicate key") {
                throw EventError("duplicate JSON object key")
            }
            throw EventError("not valid JSON: \(error)")
        }
        guard case let .object(record) = value, Set(record.keys) == envelope else {
            throw EventError("an event must be an object with exactly the keys \(envelope.sorted())")
        }
        try apply(.integer(1), record["schema"], "schema")
        guard record["schema"] == .int(1) else { throw EventError("event schema is not supported; this version reads 1") }
        guard case let .string(runId)? = record["run_id"], isRunId(runId) else {
            throw EventError("run_id must be 1-128 characters from A-Z, a-z, 0-9, '.', '_', '-'")
        }
        guard case let .string(time)? = record["time"], isEventTimestamp(time) else {
            throw EventError("time must look like 2026-01-31T23:59:59.999Z and be a valid date")
        }
        guard case let .string(typeName)? = record["type"], let type = EventType(rawValue: typeName) else {
            throw EventError("unknown event type")
        }
        try apply(.ordinal, record["session"], "session")
        try apply(.ordinal, record["seq"], "seq")
        try apply(.duration, record["elapsed_s"], "elapsed_s")
        let data = try validatePayload(type, record["data"])
        return RunEvent(schema: 1, runId: runId, session: Int(record["session"]!.intValue!),
                        seq: Int(record["seq"]!.intValue!), time: time, elapsedS: eventNumber(record["elapsed_s"]!)!,
                        type: type, data: data)
    }
}

/// Raise unless `event` may directly follow `previous` in one run's event stream.
public func checkOrder(_ previous: RunEvent?, _ event: RunEvent) throws {
    if let previous {
        if event.runId != previous.runId { throw EventError("run_id changed") }
        if event.seq <= previous.seq { throw EventError("seq must increase: \(event.seq) after \(previous.seq)") }
        if event.session < previous.session { throw EventError("session went back") }
    }
    let opens = previous == nil || event.session != previous!.session
    let opener: EventType = event.session == 1 ? .runStarted : .runResumed
    if opens {
        if event.type != opener { throw EventError("session \(event.session) must open with \(opener.rawValue)") }
    } else if event.type == .runStarted || event.type == .runResumed {
        throw EventError("\(event.type.rawValue) may only open a session")
    } else if previous!.type.isTerminal {
        throw EventError("session \(event.session) was already closed by \(previous!.type.rawValue)")
    }
}

/// Every event of a JSONL log's content, in file order, as `read_events`: any bad line,
/// and a last record without its newline, fail the whole read.
public func readEvents(_ content: Data) throws -> [RunEvent] {
    var lines = content.split(separator: 0x0A, omittingEmptySubsequences: false)
    let tail = lines.removeLast()
    if !tail.isEmpty { throw EventError("truncated record, no terminating newline", line: lines.count + 1) }
    var events: [RunEvent] = []
    for (k, line) in lines.enumerated() {
        do {
            let event = try RunEvent.parse(Data(line))
            try checkOrder(events.last, event)
            events.append(event)
        } catch let error as EventError {
            throw EventError(error.message, line: k + 1)
        }
    }
    return events
}

/// Follows an events.jsonl that a training process may still be appending to. Each
/// `poll` reads only the new bytes and validates every newly completed line strictly
/// (including its order after the previous event). An unterminated last record is
/// held back as pending: it is a write in progress, or what a crash left. When the
/// file is replaced (an event-log recovery) or shrinks, it is read again from the start.
public struct EventLogFollower: Sendable {
    public let url: URL
    public private(set) var events: [RunEvent] = []
    /// Bytes after the last newline: a record not (yet) committed.
    public private(set) var pendingBytes = 0
    /// The first invalid line; nothing after it is read.
    public private(set) var error: EventError?
    public private(set) var lastChange: Date?
    private var offset: UInt64 = 0
    private var pending = Data()
    private var fileNumber: UInt64?
    private var lines = 0

    public init(url: URL) { self.url = url }

    /// Read what was appended since the last poll. Returns whether anything changed.
    @discardableResult
    public mutating func poll() -> Bool {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else {
            let changed = !events.isEmpty || error != nil
            if changed { self = EventLogFollower(url: url) }
            return changed
        }
        let size = (attributes[.size] as? NSNumber)?.uint64Value ?? 0
        let number = (attributes[.systemFileNumber] as? NSNumber)?.uint64Value
        if number != fileNumber || size < offset + UInt64(pending.count) {
            let had = !events.isEmpty || error != nil || fileNumber != nil
            self = EventLogFollower(url: url)
            fileNumber = number
            return read(upTo: size) || had
        }
        return read(upTo: size)
    }

    private mutating func read(upTo size: UInt64) -> Bool {
        let start = offset + UInt64(pending.count)
        guard error == nil, size > start, let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard (try? handle.seek(toOffset: start)) != nil,
              let new = try? handle.read(upToCount: Int(size - start)), !new.isEmpty else { return false }
        pending.append(new)
        lastChange = Date()
        while let newline = pending.firstIndex(of: 0x0A) {
            let line = pending[pending.startIndex..<newline]
            lines += 1
            do {
                let event = try RunEvent.parse(Data(line))
                try checkOrder(events.last, event)
                events.append(event)
            } catch let failure as EventError {
                error = EventError(failure.message, line: lines)
                pending = Data()
                pendingBytes = 0
                return true
            } catch {
                return true
            }
            offset += UInt64(line.count + 1)
            pending = Data(pending[(newline + 1)...])
        }
        pendingBytes = pending.count
        return true
    }
}
