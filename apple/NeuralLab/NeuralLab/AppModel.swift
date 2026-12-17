import AppKit
import Foundation
import NNLabCore
import Observation
import SwiftUI

/// The app's state: the library folder, the selected export and its engine, and the
/// most recent traces. Inference runs off the main actor; drawing updates coalesce so
/// that at most one inference is in flight and the latest drawing is always classified.
@MainActor
@Observable
final class AppModel {
    enum EngineState {
        case none
        case loading(ExportSummary)
        case ready(ExportSummary, CoreMLEngine, ValidationSamples?)
        case failed(ExportSummary, String)
    }

    enum InputSource: Hashable {
        case drawing, sample, traceFile
    }

    enum DetailMode: Hashable {
        case lab, network, replay, compare
    }

    /// What the sidebar shows in the detail column: an export (the inference lab) or a
    /// run's training history (the training lab).
    enum SidebarItem: Hashable {
        case export(ExportSummary)
        case training(RunSummary)
        case learning(RunSummary)
    }

    private(set) var runsRoot: URL?
    private(set) var runs: [RunSummary] = []
    var selectedExport: ExportSummary? {
        didSet { if oldValue != selectedExport { Task { await loadSelectedExport() } } }
    }
    private(set) var engineState: EngineState = .none
    /// The run whose training lab is on screen; the selected export stays loaded meanwhile.
    var trainingRun: RunSummary?
    var learningRun: RunSummary?
    private var folderNames: [String] = []
    private var folderWatch: Task<Void, Never>?
    var inputSource: InputSource = .drawing
    var detailMode: DetailMode = .lab
    /// The sample (row) of the trace on screen; traces from files can hold a batch.
    var traceRow = 0
    var selectedNeuron: NeuronRef?
    /// The stage shown by the step replay.
    var replayStage = 0

    /// The trace on screen and the label of its input, if known.
    private(set) var trace: InferenceTrace?
    private(set) var traceLabel: Int?
    private(set) var traceOrigin: String?
    private(set) var recent: [InferenceTrace] = []
    private(set) var message: String?
    private(set) var savedBundle: URL?

    var strokes: [[Point2D]] = []
    var currentStroke: [Point2D] = []
    var allStrokes: [[Point2D]] { (strokes + [currentStroke]).filter { !$0.isEmpty } }
    var canvasSize = (width: 280.0, height: 280.0)
    var sampleIndex = 0
    let rasterizer = DigitRasterizer()
    static let recentLimit = 256

    private var inFlight = false
    private var pendingDrawing = false
    var computeUnits: ComputeUnits = .cpuAndNeuralEngine

    init() {
        let defaults = UserDefaults.standard
        if let units = defaults.string(forKey: "automationUnits").flatMap(ComputeUnits.init) { computeUnits = units }
        if let path = defaults.string(forKey: "runsFolder") {
            setRunsRoot(URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
        }
    }

    var sidebarSelection: SidebarItem? {
        get {
            learningRun.map(SidebarItem.learning) ?? trainingRun.map(SidebarItem.training)
                ?? selectedExport.map(SidebarItem.export)
        }
        set {
            switch newValue {
            case let .training(run)?: trainingRun = run; learningRun = nil
            case let .learning(run)?: learningRun = run; trainingRun = nil
            case let .export(export)?: trainingRun = nil; learningRun = nil; selectedExport = export
            case nil: trainingRun = nil; learningRun = nil
            }
        }
    }

    var run: RunSummary? {
        guard let export = selectedExport else { return nil }
        return runs.first { $0.exports.contains(export) }
    }

    var engine: CoreMLEngine? {
        if case let .ready(_, engine, _) = engineState { return engine }
        return nil
    }

    var samples: ValidationSamples? {
        if case let .ready(_, _, samples) = engineState { return samples }
        return nil
    }

    // MARK: library

    func chooseRunsFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = String(localized: "Choose")
        panel.message = String(localized: "Choose the folder that holds the training runs (experiments/runs).")
        if panel.runModal() == .OK, let url = panel.url { setRunsRoot(url) }
    }

    func setRunsRoot(_ url: URL) {
        runsRoot = url
        UserDefaults.standard.set(url.path, forKey: "runsFolder")
        rescan()
    }

    func rescan() {
        guard let runsRoot else { return }
        runs = Library.scan(runsRoot)
        folderNames = Self.names(in: runsRoot)
        if let training = trainingRun { trainingRun = runs.first { $0.directory == training.directory } }
        if let learning = learningRun { learningRun = runs.first { $0.directory == learning.directory } }
        watchFolder()
        if let selected = selectedExport {
            selectedExport = runs.flatMap(\.exports).first { $0.directory == selected.directory }
        }
        if selectedExport == nil { selectedExport = runs.flatMap(\.exports).first }
    }

    nonisolated static func names(in folder: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).sorted()
    }

    /// New run directories (a training run started after the library was read) appear
    /// in the sidebar without a manual reload: the folder listing is checked every 2 s.
    private func watchFolder() {
        guard folderWatch == nil else { return }
        folderWatch = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                guard let self, let root = self.runsRoot else { continue }
                let names = await Task.detached { Self.names(in: root) }.value
                if names != self.folderNames { self.rescan() }
            }
        }
    }

    // MARK: engine

    private func loadSelectedExport() async {
        trace = nil
        traceLabel = nil
        savedBundle = nil
        guard let summary = selectedExport else { engineState = .none; return }
        engineState = .loading(summary)
        let units = computeUnits
        do {
            let (engine, samples) = try await Task.detached(priority: .userInitiated) {
                let export = try ModelExport.open(summary.directory)
                let engine = try await CoreMLEngine.load(export, units: units)
                let samples = try? ValidationSamples.open(summary.directory)
                return (engine, samples)
            }.value
            guard selectedExport == summary else { return }
            engineState = .ready(summary, engine, samples)
            sampleIndex = min(sampleIndex, max((samples?.count ?? 1) - 1, 0))
            switch inputSource {
            case .drawing: classifyDrawing()
            case .sample: classifySample()
            case .traceFile: break
            }
        } catch {
            guard selectedExport == summary else { return }
            engineState = .failed(summary, "\(error)")
        }
    }

    // MARK: inference

    func classifyDrawing() {
        guard engine != nil else { return }
        let drawn = allStrokes
        if drawn.isEmpty {
            trace = nil; traceLabel = nil; traceOrigin = nil
            return
        }
        if inFlight { pendingDrawing = true; return }
        guard let image = rasterizer.rasterize(drawn, canvas: canvasSize) else { return }
        let source = rasterizer.source(strokes: drawn, canvas: canvasSize)
        Task { await classify(image: image, source: source, label: nil, origin: String(localized: "Drawing")) }
    }

    func classifySample() {
        guard let samples else { return }
        let index = sampleIndex
        guard let input = try? samples.input(index) else { return }
        let label = samples.labels[index]
        Task {
            await run(input: input, source: samples.source(index), label: label,
                      origin: String(localized: "Validation sample \(index)"))
        }
    }

    func clearDrawing() {
        strokes = []
        currentStroke = []
        classifyDrawing()
    }

    func randomSample() {
        guard let samples else { return }
        sampleIndex = Int.random(in: 0..<samples.count)
        classifySample()
    }

    func nextMisclassified() {
        // Walks forward through validation samples until the model disagrees with the label.
        guard let samples, let engine else { return }
        let start = sampleIndex
        Task {
            let found: Int? = await Task.detached(priority: .userInitiated) {
                var index = start
                for _ in 0..<samples.count {
                    index = (index + 1) % samples.count
                    guard let input = try? samples.input(index),
                          let trace = try? engine.run(input) else { continue }
                    if trace.predictedClass != samples.labels[index] { return index }
                }
                return nil
            }.value
            if let found {
                sampleIndex = found
                classifySample()
            } else {
                message = String(localized: "No misclassified validation sample found.")
            }
        }
    }

    private func classify(image: [UInt8], source: [String: JSONValue], label: Int?, origin: String) async {
        guard let input = try? InputArray.images(image, count: 1, height: 28, width: 28) else { return }
        await run(input: input, source: source, label: label, origin: origin)
        if pendingDrawing {
            pendingDrawing = false
            classifyDrawing()
        }
    }

    private func run(input: InputArray, source: [String: JSONValue], label: Int?, origin: String) async {
        guard let engine else { return }
        inFlight = true
        defer { inFlight = false }
        do {
            let result = try await Task.detached(priority: .userInitiated) {
                try engine.run(input, source: source, label: label)
            }.value
            show(result, label: label, origin: origin)
        } catch {
            message = String(localized: "Inference failed: \(String(describing: error))")
        }
    }

    private func show(_ result: InferenceTrace, label: Int?, origin: String) {
        if trace?.traceId != result.traceId { traceRow = 0; replayStage = 0 }
        trace = result
        traceLabel = label
        traceOrigin = origin
        savedBundle = nil
        recent.insert(result, at: 0)
        if recent.count > Self.recentLimit { recent.removeLast(recent.count - Self.recentLimit) }
    }

    // MARK: trace files

    func openTraceBundle() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = String(localized: "Open")
        panel.message = String(localized: "Choose a trace bundle (a folder with trace.json and tensors.bin).")
        if let run { panel.directoryURL = run.directory.appendingPathComponent("traces") }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let opened = try TraceBundle.read(url)
            inputSource = .traceFile
            show(opened, label: opened.input["source"]?["label"]?.intValue, origin: String(localized: "Trace file"))
        } catch {
            message = String(localized: "Could not open the trace: \(String(describing: error))")
        }
    }

    func saveTrace() {
        guard let trace, let run else { return }
        do {
            savedBundle = try TraceBundle.write(trace, to: run.directory.appendingPathComponent("traces"))
            rescan()
        } catch {
            message = String(localized: "Could not save the trace: \(String(describing: error))")
        }
    }

    func dismissMessage() { message = nil }

    func show(message text: String) { message = text }

    /// A second trace of the same input in the run's traces folder: a trace of the same
    /// model whose raw input row equals this one's, preferring the NumPy reference.
    func findReference(for item: TraceRow) async -> TraceRow? {
        guard let run else { return nil }
        let folder = run.directory.appendingPathComponent("traces")
        let currentId = item.trace.traceId
        let sendable = SendableTrace(item.trace, item.row)
        return await Task.detached(priority: .userInitiated) { () -> TraceRow? in
            let item = TraceRow(trace: sendable.trace, row: sendable.row)
            let bundles = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
            var found: [TraceRow] = []
            for url in bundles.prefix(2000) {
                guard let candidate = try? TraceBundle.read(url), candidate.traceId != currentId,
                      let r = matchingRow(candidate, input: item) else { continue }
                found.append(TraceRow(trace: candidate, row: r))
            }
            let reference = found.first { $0.trace.backend["name"]?.stringValue == "numpy-reference" }
            return reference ?? found.first { $0.trace.backend["name"] != item.trace.backend["name"] } ?? found.first
        }.value
    }

    // MARK: automation (profiling the app process, D30)

    /// With `-automationExport <export> -automationBench <seconds>`, the app loads the
    /// export and classifies validation samples through the same path as the UI for the
    /// given time, prints a JSON line with the counts and quits.
    func runAutomationIfRequested() {
        let defaults = UserDefaults.standard
        guard let path = defaults.string(forKey: "automationExport") else { return }
        let seconds = max(defaults.double(forKey: "automationBench"), 1)
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        guard let summary = Library.export(url) else {
            FileHandle.standardError.write(Data("automation: not an export: \(path)\n".utf8))
            exit(2)
        }
        inputSource = .sample
        selectedExport = summary
        Task {
            while case .loading = engineState { try? await Task.sleep(for: .milliseconds(20)) }
            guard let engine, let samples else {
                FileHandle.standardError.write(Data("automation: the export could not be loaded or has no samples\n".utf8))
                exit(1)
            }
            if let output = defaults.string(forKey: "automationRender") {
                await renderForAutomation(to: URL(fileURLWithPath: output), samples: samples)
                exit(0)
            }
            let deadline = Date().addingTimeInterval(seconds)
            var calls = 0, correct = 0
            while Date() < deadline {
                sampleIndex = calls % samples.count
                guard let input = try? samples.input(sampleIndex) else { break }
                await run(input: input, source: samples.source(sampleIndex), label: samples.labels[sampleIndex],
                          origin: "automation")
                if trace?.predictedClass == samples.labels[sampleIndex] { correct += 1 }
                calls += 1
            }
            let level = engine.evidence["level"]?.stringValue ?? "?"
            print("{\"calls\":\(calls),\"correct\":\(correct),\"units\":\"\(engine.units.rawValue)\",\"evidence\":\"\(level)\"}")
            fflush(stdout)
            exit(0)
        }
    }

    /// With `-automationRender <png>`: classifies validation sample `-automationSample`
    /// (default 0), selects `-automationNeuron layer:neuron` if given, and renders the
    /// network view (`-automationMode network`, default) or the inference output offscreen.
    /// Used to check the views when no window can be captured.
    private func renderForAutomation(to output: URL, samples: ValidationSamples) async {
        let defaults = UserDefaults.standard
        let index = min(max(defaults.integer(forKey: "automationSample"), 0), samples.count - 1)
        // Fill the history with a few earlier samples first.
        for k in stride(from: max(index - 12, 0), to: index, by: 1) {
            guard let input = try? samples.input(k) else { continue }
            await run(input: input, source: samples.source(k), label: samples.labels[k], origin: "automation")
        }
        sampleIndex = index
        guard let input = try? samples.input(index) else { exit(1) }
        await run(input: input, source: samples.source(index), label: samples.labels[index],
                  origin: String(localized: "Validation sample \(index)"))
        if let spec = defaults.string(forKey: "automationNeuron") {
            let parts = spec.split(separator: ":").compactMap { Int($0) }
            if parts.count == 2 { selectedNeuron = NeuronRef(layer: parts[0], neuron: parts[1]) }
        }
        guard let trace else { exit(1) }
        let network = defaults.string(forKey: "automationMode") != "lab"
        let content = VStack(alignment: .leading, spacing: 20) {
            if network {
                NetworkView(trace: trace, row: 0)
            } else {
                PipelineSection(trace: trace, row: 0)
                OutputSection(trace: trace, row: 0)
            }
        }
        .padding(20)
        .frame(width: 900)
        .background(Color(nsColor: .windowBackgroundColor))
        .environment(self)
        .environment(\.colorScheme, .dark)
        let renderer = ImageRenderer(content: content)
        renderer.scale = 2
        guard let image = renderer.nsImage, let tiff = image.tiffRepresentation,
              let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else {
            FileHandle.standardError.write(Data("automation: rendering failed\n".utf8))
            exit(1)
        }
        do { try png.write(to: output) } catch { exit(1) }
        print("{\"rendered\":\"\(output.path)\",\"prediction\":\(trace.predictedClass ?? -1),\"label\":\(samples.labels[index])}")
        fflush(stdout)
    }
}
