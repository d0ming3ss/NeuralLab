import Foundation

/// What a run's events say, arranged for display. Built only from validated events;
/// nothing is interpolated or invented. Positions on the "epoch" axis are taken from
/// the events: a logged batch at epoch e, batch b of n sits at e − 1 + b/n, an epoch's
/// training mean at e, a validation after epoch e at e (epoch 0: before training).
public struct TrainingHistory: Sendable {
    public struct Session: Sendable, Identifiable {
        public var id: Int { number }
        public let number: Int
        /// The epoch a resumed session continued from, and its checkpoint.
        public let fromEpoch: Int?
        public let checkpoint: String?
        public var events = 0
        public var end: Outcome?
    }

    public enum Outcome: Sendable, Equatable {
        case completed(epochs: Int)
        case earlyStopped(epochs: Int)
        case interrupted(abort: Bool)
        case failed(errorType: String, message: String, phase: String)
    }

    public struct BatchPoint: Sendable, Identifiable {
        public var id: Int { seq }
        public let seq: Int
        public let session: Int
        public let epoch: Int
        public let batch: Int
        public let step: Int
        public let position: Double
        public let loss: Double
        public let accuracy: Double
    }

    public struct EpochPoint: Sendable, Identifiable {
        public var id: Int { seq }
        public let seq: Int
        public let session: Int
        public let epoch: Int
        public let loss: Double
        public let accuracy: Double
        public let durationS: Double
        public let samplesPerS: Double?
    }

    public struct ValidationPoint: Sendable, Identifiable {
        public var id: Int { seq }
        public let seq: Int
        public let session: Int
        public let epoch: Int
        public let loss: Double
        public let accuracy: Double
        public let improved: Bool
        public let bestEpoch: Int?
        public let badRounds: Int
    }

    public struct Checkpoint: Sendable, Identifiable {
        public var id: Int { seq }
        public let seq: Int
        public let session: Int
        public let kind: String
        public let epoch: Int
        public let path: String
        public let bytes: Int
    }

    public struct EarlyStop: Sendable {
        public let epoch: Int
        public let bestEpoch: Int
        public let bestValue: Double
        public let patience: Int
    }

    public private(set) var runId: String?
    public private(set) var runName: String?
    public private(set) var layerSizes: [Int] = []
    public private(set) var optimizer: String?
    public private(set) var learningRate: Double?
    public private(set) var batchSize: Int?
    public private(set) var plannedEpochs: Int?
    public private(set) var patience: Int?
    public private(set) var monitor: String?
    public private(set) var datasetSizes: (train: Int, val: Int, test: Int)?
    public private(set) var sessions: [Session] = []
    public private(set) var batches: [BatchPoint] = []
    public private(set) var epochs: [EpochPoint] = []
    public private(set) var validations: [ValidationPoint] = []
    public private(set) var checkpoints: [Checkpoint] = []
    public private(set) var earlyStops: [EarlyStop] = []
    /// The epoch in progress (started, not completed) and its batch count.
    public private(set) var openEpoch: (epoch: Int, batches: Int)?
    public private(set) var lastEvent: RunEvent?
    public private(set) var eventCount = 0
    private var batchesPerEpoch: [Int: Int] = [:]

    public init() {}

    public init(_ events: [RunEvent]) {
        for event in events { add(event) }
    }

    /// Whether the last session has ended with a terminal event.
    public var isClosed: Bool { sessions.last?.end != nil }

    public var bestValidation: ValidationPoint? {
        guard let best = validations.last(where: { $0.bestEpoch != nil })?.bestEpoch else { return nil }
        return validations.last { $0.epoch == best }
    }

    public mutating func add(_ event: RunEvent) {
        eventCount += 1
        lastEvent = event
        if !sessions.isEmpty, event.session == sessions[sessions.count - 1].number {
            sessions[sessions.count - 1].events += 1
        }
        switch event.type {
        case .runStarted:
            runId = event.runId
            let config = event["config"], backend = event["backend"]
            runName = config?["run_name"]?.stringValue
            layerSizes = (backend?["layer_sizes"] ?? config?["model"]?["layer_sizes"])?.arrayValue?
                .compactMap { $0.intValue.map { Int($0) } } ?? []
            optimizer = config?["optimizer"]?["name"]?.stringValue
            learningRate = config?["optimizer"]?["learning_rate"].flatMap(eventNumber)
            batchSize = config?["training"]?["batch_size"]?.intValue.map { Int($0) }
            plannedEpochs = config?["training"]?["epochs"]?.intValue.map { Int($0) }
            patience = config?["early_stopping"]?["patience"]?.intValue.map { Int($0) }
            monitor = config?["early_stopping"]?["monitor"]?.stringValue
            if let sizes = event["dataset"]?["sizes"], let train = sizes["train"]?.intValue,
               let val = sizes["val"]?.intValue, let test = sizes["test"]?.intValue {
                datasetSizes = (Int(train), Int(val), Int(test))
            }
            sessions.append(Session(number: event.session, fromEpoch: nil, checkpoint: nil, events: 1))
        case .runResumed:
            sessions.append(Session(number: event.session, fromEpoch: event.int("from_epoch"),
                                    checkpoint: event["checkpoint"]?.stringValue, events: 1))
            openEpoch = nil
        case .epochStarted:
            let epoch = event.int("epoch")!, count = event.int("num_batches")!
            batchesPerEpoch[epoch] = count
            openEpoch = (epoch, count)
        case .batchCompleted:
            let epoch = event.int("epoch")!, batch = event.int("batch")!
            let count = batchesPerEpoch[epoch] ?? batch
            batches.append(BatchPoint(seq: event.seq, session: event.session, epoch: epoch, batch: batch,
                                      step: event.int("step")!,
                                      position: Double(epoch - 1) + Double(batch) / Double(max(count, 1)),
                                      loss: event.double("loss")!, accuracy: event.double("accuracy")!))
        case .epochCompleted:
            epochs.append(EpochPoint(seq: event.seq, session: event.session, epoch: event.int("epoch")!,
                                     loss: event.double("loss")!, accuracy: event.double("accuracy")!,
                                     durationS: event.double("duration_s")!, samplesPerS: event.double("samples_per_s")))
            if openEpoch?.epoch == event.int("epoch") { openEpoch = nil }
        case .validationCompleted:
            validations.append(ValidationPoint(seq: event.seq, session: event.session, epoch: event.int("epoch")!,
                                               loss: event.double("loss")!, accuracy: event.double("accuracy")!,
                                               improved: event["improved"] == .bool(true),
                                               bestEpoch: event.int("best_epoch"),
                                               badRounds: event.int("bad_rounds")!))
        case .checkpointSaved:
            checkpoints.append(Checkpoint(seq: event.seq, session: event.session,
                                          kind: event["kind"]?.stringValue ?? "", epoch: event.int("epoch")!,
                                          path: event["path"]?.stringValue ?? "", bytes: event.int("bytes")!))
        case .earlyStoppingTriggered:
            earlyStops.append(EarlyStop(epoch: event.int("epoch")!, bestEpoch: event.int("best_epoch")!,
                                        bestValue: event.double("best_value")!, patience: event.int("patience")!))
        case .trainingCompleted:
            let n = event.int("epochs_completed")!
            close(event["status"]?.stringValue == "early_stopped" ? .earlyStopped(epochs: n) : .completed(epochs: n))
        case .trainingInterrupted:
            close(.interrupted(abort: event["abort"] == .bool(true)))
        case .trainingFailed:
            close(.failed(errorType: event["error_type"]?.stringValue ?? "", message: event["message"]?.stringValue ?? "",
                          phase: event["phase"]?.stringValue ?? ""))
        }
    }

    private mutating func close(_ outcome: Outcome) {
        if !sessions.isEmpty { sessions[sessions.count - 1].end = outcome }
        openEpoch = nil
    }
}
