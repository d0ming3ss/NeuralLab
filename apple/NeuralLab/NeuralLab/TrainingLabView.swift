import Charts
import NNLabCore
import SwiftUI

/// Follows a run's events.jsonl: polls it twice a second off the main actor and adds
/// the newly committed, validated events to the history. Read-only (D28: files only).
@MainActor
@Observable
final class TrainingMonitor {
    let run: RunSummary
    private(set) var history = TrainingHistory()
    private(set) var error: EventError?
    private(set) var pendingBytes = 0
    private(set) var lastChange: Date?
    private(set) var hasLog = false
    private var follower: EventLogFollower
    private var task: Task<Void, Never>?
    static let interval: Duration = .milliseconds(500)

    init(run: RunSummary) {
        self.run = run
        follower = EventLogFollower(url: run.directory.appendingPathComponent("events.jsonl"))
    }

    func start() {
        guard task == nil else { return }
        task = Task { [weak self] in
            while !Task.isCancelled {
                await self?.poll()
                try? await Task.sleep(for: Self.interval)
            }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
    }

    func poll() async {
        let current = follower
        let (changed, next, exists) = await Task.detached(priority: .utility) { () -> (Bool, EventLogFollower, Bool) in
            var follower = current
            let changed = follower.poll()
            return (changed, follower, FileManager.default.fileExists(atPath: follower.url.path))
        }.value
        follower = next
        hasLog = exists
        guard changed else { return }
        let events = next.events
        let known = history.eventCount
        if events.count < known || (known > 0 && events[known - 1].seq != history.lastEvent?.seq) {
            history = TrainingHistory(events)      // the log was replaced (event-log recovery)
        } else if events.count > known {
            var updated = history
            for event in events[known...] { updated.add(event) }
            history = updated
        }
        error = next.error
        pendingBytes = next.pendingBytes
        lastChange = next.lastChange
    }
}

struct TrainingLabView: View {
    let run: RunSummary
    @State private var monitor: TrainingMonitor?

    var body: some View {
        Group {
            if let monitor, monitor.run.directory == run.directory {
                TrainingDashboard(monitor: monitor)
            } else {
                ProgressView()
            }
        }
        .task(id: run.directory) {
            monitor?.stop()
            let next = TrainingMonitor(run: run)
            monitor = next
            next.start()
        }
        .onDisappear { monitor?.stop() }
    }
}

struct TrainingDashboard: View {
    let monitor: TrainingMonitor

    var body: some View {
        let history = monitor.history
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                TrainingHeader(monitor: monitor)
                if let error = monitor.error {
                    Label {
                        Text("events.jsonl is invalid at line \(error.line ?? 0): \(error.message). Reading stops there; nothing after that line is shown.")
                    } icon: { Image(systemName: "exclamationmark.octagon.fill") }
                    .foregroundStyle(.red)
                }
                if !monitor.hasLog {
                    Label("This run has no events.jsonl.", systemImage: "doc.questionmark").foregroundStyle(.secondary)
                } else if history.eventCount > 0 {
                    HStack(alignment: .top, spacing: 16) {
                        MetricChart(history: history, metric: .loss)
                        MetricChart(history: history, metric: .accuracy)
                    }
                    .frame(height: 260)
                    EpochTable(history: history)
                    HStack(alignment: .top, spacing: 24) {
                        SessionList(history: history)
                        CheckpointList(history: history)
                    }
                    Text("Read-only: the lab reads the run's events.jsonl, which nnlab.train writes. Every line is validated like nnlab.training.events.read_events; nothing is interpolated.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct TrainingHeader: View {
    let monitor: TrainingMonitor

    var body: some View {
        let history = monitor.history
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Text(verbatim: history.runName ?? monitor.run.name).font(.title2.bold())
                    Text(verbatim: (history.layerSizes.isEmpty ? monitor.run.layerSizes : history.layerSizes)
                        .map(String.init).joined(separator: "-"))
                        .font(.title3.monospacedDigit()).foregroundStyle(.secondary)
                }
                Text(verbatim: monitor.run.runId).font(.caption.monospaced()).foregroundStyle(.secondary)
                HStack(spacing: 14) {
                    if let optimizer = history.optimizer, let lr = history.learningRate {
                        Text(verbatim: "\(optimizer) · lr \(lr.formatted())")
                    }
                    if let batch = history.batchSize { Text("batch \(batch)") }
                    if let epochs = history.plannedEpochs { Text("\(epochs) epochs planned at the start") }
                    if let patience = history.patience { Text("patience \(patience)") }
                    if let sizes = history.datasetSizes {
                        Text("train \(sizes.train) · val \(sizes.val) · test \(sizes.test)")
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            TimelineView(.periodic(from: .now, by: 1)) { context in
                VStack(alignment: .trailing, spacing: 4) {
                    StatusBadge(history: history, lastChange: monitor.lastChange, now: context.date,
                                invalid: monitor.error != nil)
                    if let last = history.lastEvent {
                        Text("\(history.eventCount) events · seq \(last.seq) · session \(last.session)")
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    if let open = history.openEpoch {
                        let done = history.batches.last { $0.epoch == open.epoch }?.batch ?? 0
                        ProgressView(value: Double(done), total: Double(open.batches)) {
                            Text("Epoch \(open.epoch) · last logged batch \(done) of \(open.batches)")
                                .font(.caption)
                        }
                        .frame(width: 240)
                    }
                    if monitor.pendingBytes > 0 {
                        Text("\(monitor.pendingBytes) bytes of an unfinished record held back")
                            .font(.caption2).foregroundStyle(.orange)
                    }
                }
            }
        }
    }
}

struct StatusBadge: View {
    let history: TrainingHistory
    let lastChange: Date?
    let now: Date
    var invalid = false
    static let liveWindow: TimeInterval = 15

    var body: some View {
        let (text, color, symbol) = describe()
        Label { text } icon: { Image(systemName: symbol) }
            .font(.callout.bold())
            .foregroundStyle(color)
            .padding(.horizontal, 10).padding(.vertical, 4)
            .background(color.opacity(0.15), in: Capsule())
    }

    func describe() -> (Text, Color, String) {
        if invalid { return (Text("Invalid events.jsonl"), .red, "exclamationmark.octagon.fill") }
        switch history.sessions.last?.end {
        case .completed?: return (Text("Completed"), .green, "checkmark.circle.fill")
        case .earlyStopped?: return (Text("Early stopped"), .green, "checkmark.circle.fill")
        case let .interrupted(abort)?:
            return (abort ? Text("Aborted") : Text("Interrupted"), .orange, "pause.circle.fill")
        case .failed?: return (Text("Failed"), .red, "xmark.octagon.fill")
        case nil:
            if history.eventCount == 0 { return (Text("No events yet"), .secondary, "hourglass") }
            if let lastChange, now.timeIntervalSince(lastChange) < Self.liveWindow {
                return (Text("Training · last record \(Int(now.timeIntervalSince(lastChange))) s ago"), .blue,
                        "dot.radiowaves.left.and.right")
            }
            return (Text("No terminal event: still running elsewhere, or the session ended without one"), .orange,
                    "questionmark.circle")
        }
    }
}

enum TrainingMetric {
    case loss, accuracy
}

struct MetricChart: View {
    let history: TrainingHistory
    let metric: TrainingMetric

    var body: some View {
        let batchName = String(localized: "logged batches")
        let trainName = String(localized: "training (epoch mean)")
        let valName = String(localized: "validation")
        let best = history.bestValidation
        let upper = Double(max(history.plannedEpochs ?? 1, history.epochs.map(\.epoch).max() ?? 1,
                               history.validations.map(\.epoch).max() ?? 1))
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(metric == .loss ? "Loss" : "Accuracy").font(.headline)
                if logScale { Text("log scale").font(.caption).foregroundStyle(.secondary) }
            }
            Chart {
                ForEach(history.batches) { b in
                    PointMark(x: .value("Epoch", b.position), y: .value("Value", value(b.loss, b.accuracy)))
                        .foregroundStyle(by: .value("Series", batchName))
                        .symbolSize(10)
                        .opacity(0.55)
                }
                ForEach(history.epochs) { e in
                    LineMark(x: .value("Epoch", Double(e.epoch)), y: .value("Value", value(e.loss, e.accuracy)),
                             series: .value("Line", "train \(e.session)"))
                        .foregroundStyle(by: .value("Series", trainName))
                    PointMark(x: .value("Epoch", Double(e.epoch)), y: .value("Value", value(e.loss, e.accuracy)))
                        .foregroundStyle(by: .value("Series", trainName))
                        .symbolSize(22)
                }
                ForEach(history.validations) { v in
                    LineMark(x: .value("Epoch", Double(v.epoch)), y: .value("Value", value(v.loss, v.accuracy)),
                             series: .value("Line", "val \(v.session)"))
                        .foregroundStyle(by: .value("Series", valName))
                    PointMark(x: .value("Epoch", Double(v.epoch)), y: .value("Value", value(v.loss, v.accuracy)))
                        .foregroundStyle(by: .value("Series", valName))
                        .symbolSize(22)
                }
                if let best {
                    RuleMark(x: .value("Epoch", Double(best.epoch)))
                        .foregroundStyle(.green.opacity(0.6))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        .annotation(position: .top, alignment: .leading) {
                            Text("best \(best.epoch)").font(.caption2).foregroundStyle(.green)
                                .padding(.leading, 4)
                        }
                }
                ForEach(history.sessions.filter { $0.fromEpoch != nil }) { s in
                    RuleMark(x: .value("Epoch", Double(s.fromEpoch!)))
                        .foregroundStyle(.secondary)
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [2, 2]))
                        .annotation(position: .top, alignment: .trailing) {
                            Text("session \(s.number)").font(.caption2).foregroundStyle(.secondary)
                                .padding(.trailing, 4)
                        }
                }
            }
            .padding(.top, 14)  // room for the rule annotations above the plot
            .chartForegroundStyleScale([batchName: Color.gray, trainName: Color.orange, valName: Color.blue])
            .chartXScale(domain: 0...upper)
            .chartXAxisLabel { Text("epoch") }
            .chartYScale(type: logScale ? .log : .linear)
            .chartLegend(position: .bottom)
        }
        .frame(maxWidth: .infinity)
    }

    func value(_ loss: Double, _ accuracy: Double) -> Double { metric == .loss ? loss : accuracy }

    /// Loss on a log scale, so the untrained validation (epoch 0) does not flatten the
    /// rest; only when every value is positive.
    var logScale: Bool {
        metric == .loss && history.batches.allSatisfy { $0.loss > 0 } && history.epochs.allSatisfy { $0.loss > 0 }
            && history.validations.allSatisfy { $0.loss > 0 }
    }
}

struct EpochTable: View {
    let history: TrainingHistory

    var body: some View {
        let validations = Dictionary(history.validations.map { ("\($0.session)-\($0.epoch)", $0) },
                                     uniquingKeysWith: { _, last in last })
        VStack(alignment: .leading, spacing: 6) {
            Text("Epochs").font(.headline)
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 4) {
                GridRow {
                    Text("Epoch"); Text("Session"); Text("Train loss"); Text("Train accuracy")
                    Text("Val loss"); Text("Val accuracy"); Text("Best"); Text("Bad rounds")
                    Text("Duration"); Text("Samples/s")
                }
                .font(.caption.bold()).foregroundStyle(.secondary)
                if let v0 = history.validations.first(where: { $0.epoch == 0 }) {
                    GridRow {
                        Text(verbatim: "0"); Text(verbatim: "\(v0.session)"); Text(verbatim: "—"); Text(verbatim: "—")
                        Text(verbatim: v0.loss.formatted(.number.precision(.fractionLength(4))))
                        Text(verbatim: v0.accuracy.formatted(.percent.precision(.fractionLength(2))))
                        Text(verbatim: ""); Text(verbatim: "\(v0.badRounds)"); Text(verbatim: ""); Text(verbatim: "")
                    }
                }
                ForEach(history.epochs) { e in
                    let v = validations["\(e.session)-\(e.epoch)"]
                    GridRow {
                        Text(verbatim: "\(e.epoch)")
                        Text(verbatim: "\(e.session)")
                        Text(verbatim: e.loss.formatted(.number.precision(.fractionLength(4))))
                        Text(verbatim: e.accuracy.formatted(.percent.precision(.fractionLength(2))))
                        Text(verbatim: v.map { $0.loss.formatted(.number.precision(.fractionLength(4))) } ?? "—")
                        Text(verbatim: v.map { $0.accuracy.formatted(.percent.precision(.fractionLength(2))) } ?? "—")
                        if v?.improved == true {
                            Image(systemName: "star.fill").foregroundStyle(.green)
                        } else {
                            Text(verbatim: "")
                        }
                        Text(verbatim: v.map { "\($0.badRounds)" } ?? "—")
                        Text(verbatim: e.durationS < 1
                             ? "\((e.durationS * 1000).formatted(.number.precision(.fractionLength(1)))) ms"
                             : "\(e.durationS.formatted(.number.precision(.fractionLength(2)))) s")
                        Text(verbatim: e.samplesPerS.map { $0.formatted(.number.precision(.fractionLength(0))) } ?? "—")
                    }
                    .font(.callout.monospacedDigit())
                }
            }
            if let stop = history.earlyStops.last {
                Text("Early stopping after epoch \(stop.epoch): no improvement for \(stop.patience) validations since epoch \(stop.bestEpoch) (best \(stop.bestValue.formatted(.number.precision(.fractionLength(4))))).")
                    .font(.callout).foregroundStyle(.orange)
            }
        }
    }
}

struct SessionList: View {
    let history: TrainingHistory

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Sessions").font(.headline)
            ForEach(history.sessions) { s in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(verbatim: "\(s.number)").font(.callout.monospacedDigit().bold())
                    VStack(alignment: .leading, spacing: 2) {
                        if let from = s.fromEpoch {
                            Text("resumed from epoch \(from) (\(s.checkpoint ?? ""))")
                        } else {
                            Text("started")
                        }
                        outcome(s.end).foregroundStyle(.secondary)
                        Text("\(s.events) events").font(.caption).foregroundStyle(.secondary)
                    }
                    .font(.callout)
                }
            }
        }
        .frame(minWidth: 260, alignment: .leading)
    }

    func outcome(_ end: TrainingHistory.Outcome?) -> Text {
        switch end {
        case let .completed(epochs)?: return Text("completed, \(epochs) epochs")
        case let .earlyStopped(epochs)?: return Text("stopped early, \(epochs) epochs")
        case let .interrupted(abort)?: return abort ? Text("aborted") : Text("interrupted")
        case let .failed(errorType, message, phase)?: return Text("failed in \(phase): \(errorType): \(message)")
        case nil: return Text("no terminal event")
        }
    }
}

struct CheckpointList: View {
    let history: TrainingHistory

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Checkpoints").font(.headline)
            if history.checkpoints.isEmpty {
                Text("none saved").font(.callout).foregroundStyle(.secondary)
            }
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 3) {
                ForEach(history.checkpoints.suffix(12)) { c in
                    GridRow {
                        Text(verbatim: c.kind).font(.callout.bold())
                            .foregroundStyle(c.kind == "best" ? Color.green : Color.primary)
                        Text("epoch \(c.epoch)")
                        Text(verbatim: c.path).font(.caption.monospaced()).foregroundStyle(.secondary)
                        Text(verbatim: ByteCountFormatter.string(fromByteCount: Int64(c.bytes), countStyle: .file))
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
            }
            if history.checkpoints.count > 12 {
                Text("the last 12 of \(history.checkpoints.count)").font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}
