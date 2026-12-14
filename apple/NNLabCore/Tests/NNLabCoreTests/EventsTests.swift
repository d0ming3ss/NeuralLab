import Foundation
import Testing
@testable import NNLabCore

// The cross-language agreement of readEvents with Python's read_events is tested in
// tests/training/test_swift_event_reader.py; these tests cover the follower and the history.

private let smoke = fixtures.appendingPathComponent("events/smoke.jsonl")

private func temporaryLog() throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    return directory.appendingPathComponent("events.jsonl")
}

private func append(_ data: Data, to url: URL) throws {
    if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
    let handle = try FileHandle(forWritingTo: url)
    try handle.seekToEnd()
    try handle.write(contentsOf: data)
    try handle.close()
}

@Test func smokeLogReadsWithTwoSessions() throws {
    let events = try readEvents(Data(contentsOf: smoke))
    #expect(events.count == 78)
    #expect(events.first?.type == .runStarted && events[48].type == .runResumed)
    let history = TrainingHistory(events)
    #expect(history.sessions.map(\.number) == [1, 2])
    #expect(history.sessions[1].fromEpoch == 6)
    #expect(history.sessions.map(\.end) == [.completed(epochs: 6), .completed(epochs: 10)])
    #expect(history.sessions.map(\.events) == [48, 30])
    #expect(history.epochs.map(\.epoch) == Array(1...10))
    #expect(history.validations.first?.epoch == 0)
    #expect(history.bestValidation?.epoch == 6)
    #expect(history.isClosed && history.openEpoch == nil)
    #expect(history.batches.count == 30)
    // a logged batch sits at epoch − 1 + batch / num_batches
    let first = history.batches[0]
    #expect(first.position > 0 && first.position <= 1 && first.epoch == 1)
}

@Test func followerReadsAppendedRecordsAndHoldsAPartialOne() throws {
    let content = try Data(contentsOf: smoke)
    let lines = content.split(separator: 0x0A).map { Data($0) + Data([0x0A]) }
    let url = try temporaryLog()
    var follower = EventLogFollower(url: url)
    let changed1 = follower.poll()
    #expect(!changed1)  // no file yet
    try append(lines[0] + lines[1], to: url)
    let changed2 = follower.poll()
    #expect(changed2)
    #expect(follower.events.count == 2 && follower.pendingBytes == 0)
    let changed3 = follower.poll()
    #expect(!changed3)  // nothing new
    let third = lines[2]
    try append(third.prefix(10), to: url)
    let changed4 = follower.poll()
    #expect(changed4)
    #expect(follower.events.count == 2 && follower.pendingBytes == 10)
    try append(third.dropFirst(10) + lines[3], to: url)
    let changed5 = follower.poll()
    #expect(changed5)
    #expect(follower.events.count == 4 && follower.pendingBytes == 0 && follower.error == nil)
    for line in lines.dropFirst(4) { try append(line, to: url) }
    follower.poll()
    #expect(follower.events.count == 78)
    #expect(follower.events.map(\.seq) == Array(1...78))
}

@Test func followerStopsAtAnInvalidLineAndRestartsWhenTheFileIsReplaced() throws {
    let content = try Data(contentsOf: smoke)
    let lines = content.split(separator: 0x0A).map { Data($0) + Data([0x0A]) }
    let url = try temporaryLog()
    try append(lines[0] + lines[2], to: url)  // seq 1 then seq 3 is fine; then seq 2 is out of order
    try append(lines[1] + lines[3], to: url)
    var follower = EventLogFollower(url: url)
    follower.poll()
    #expect(follower.events.count == 2)
    #expect(follower.error?.line == 3)
    try append(lines[4], to: url)
    let changed6 = follower.poll()
    #expect(!changed6)  // nothing is read after an error
    // an event-log recovery replaces the file atomically
    let replacement = url.deletingLastPathComponent().appendingPathComponent("new")
    try (lines[0] + lines[1]).write(to: replacement)
    _ = try FileManager.default.replaceItemAt(url, withItemAt: replacement)
    let changed7 = follower.poll()
    #expect(changed7)
    #expect(follower.events.count == 2 && follower.error == nil)
    try append(lines[2], to: url)
    follower.poll()
    #expect(follower.events.map(\.seq) == [1, 2, 3])
}

@Test func readEventsReportsTheLineOfATruncatedRecord() throws {
    var content = try Data(contentsOf: smoke)
    content.removeLast()
    #expect(throws: EventError("truncated record, no terminating newline", line: 78)) { try readEvents(content) }
    #expect(try readEvents(Data()).isEmpty)
}

@Test func userPathGuardMatchesThePythonPattern() {
    for text in ["/Users/a", "/x", "see /tmp/x", "file://x", "~/x", "at ~u.v/x", "C:\\x", "(/var/folders/x)",
                 "a\n/home/x"] {
        #expect(containsUserPath(text), "\(text)")
    }
    for text in ["", "/", "//x", "/ x", "a-/tmp/x", "a/tmp/x", "\u{E9}/tmp/x", "~user", "~1/x", "aC:\\x", "a /var/x",
                 "a /Volumes", "checkpoints/latest.npz", "/\u{1C}x", "/\u{0B}x", "/\u{2003}x"] {
        #expect(!containsUserPath(text), "\(text)")
    }
}

@Test func timestampsMustNameARealMoment() {
    #expect(isEventTimestamp("2024-02-29T23:59:59.999Z"))
    #expect(!isEventTimestamp("2026-02-29T00:00:00.000Z"))
    #expect(!isEventTimestamp("2026-01-01T24:00:00.000Z"))
    #expect(!isEventTimestamp("0000-01-01T00:00:00.000Z"))
    #expect(!isEventTimestamp("2026-01-01T00:00:00Z"))
    #expect(!isEventTimestamp("2026-01-01T00:00:00.000+"))
}
