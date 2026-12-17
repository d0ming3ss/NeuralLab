import Charts
import NNLabCore
import SwiftUI

// Phase 4C: the Learning view. It shows a training-step trace (python -m nnlab.steptrace)
// value by value: what one optimizer step did, which samples made up a neuron's
// gradient, and how the step changed the weights. Read-only; every value is the
// trace's own (observed) or computed from it and labelled derived.

/// Short number text: 3 significant digits, scientific when small or large.
func short(_ value: Double) -> String {
    let magnitude = abs(value)
    if value == 0 { return "0" }
    if magnitude < 1e-3 || magnitude >= 1e5 { return String(format: "%.2e", value) }
    return String(format: "%.4g", value)
}

/// Opens a step trace and verifies it (float64 checks, the Swift port of 4B), off the main actor.
@MainActor
@Observable
final class StepTraceSession {
    let summary: StepTraceSummary
    private(set) var trace: StepTrace?
    private(set) var checks: [StageCheck] = []
    private(set) var error: String?

    init(summary: StepTraceSummary) { self.summary = summary }

    private(set) var verifying = false

    /// Reads the trace, shows it, then verifies it (the checks take a while in a Debug build).
    func load() async {
        let directory = summary.directory
        let read = await Task.detached(priority: .userInitiated) { Result { try StepTraceBundle.read(directory) } }.value
        switch read {
        case let .success(trace):
            self.trace = trace
            verifying = true
            checks = await Task.detached(priority: .utility) { verifyStepTrace(trace) }.value
            verifying = false
        case let .failure(failure): error = String(describing: failure)
        }
    }

    var passedCount: Int { checks.filter { $0.passed == true }.count }
    var ranCount: Int { checks.filter { $0.passed != nil }.count }
    var allPassed: Bool { ranCount > 0 && passedCount == ranCount }
}

enum LearningTab: String, CaseIterable, Identifiable {
    case overview, batch, neuron
    var id: String { rawValue }
    var title: LocalizedStringKey {
        switch self {
        case .overview: "Step overview"
        case .batch: "Batch"
        case .neuron: "Neuron"
        }
    }
}

struct LearningView: View {
    let run: RunSummary
    @State private var selected: StepTraceSummary?
    @State private var session: StepTraceSession?
    @State private var compareWith: StepTraceSummary?
    @State private var compareSession: StepTraceSession?
    @State private var stepIndex = 0
    @State private var tab: LearningTab = .overview
    @State private var layer = 1
    @State private var neuron = 0

    var body: some View {
        Group {
            if run.stepTraces.isEmpty {
                ContentUnavailableView {
                    Label("No step traces yet", systemImage: "brain")
                } description: {
                    Text("Record optimizer steps of this run, value by value (a short CPU computation; the run is not changed):")
                    Text(verbatim: "PYTHONPATH=src python -m nnlab.steptrace record --run experiments/runs/\(run.directory.lastPathComponent) --source init --steps 8")
                        .font(.system(.body, design: .monospaced))
                        .textSelection(.enabled)
                }
            } else if let session, let trace = session.trace {
                content(session: session, trace: trace)
            } else if let error = session?.error {
                ContentUnavailableView {
                    Label("The step trace could not be read", systemImage: "exclamationmark.triangle")
                } description: { Text(verbatim: error).textSelection(.enabled) }
            } else {
                ProgressView("Reading the step trace…")
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(LearningBackdrop())
        .task(id: run.directory) {
            if selected == nil || !run.stepTraces.contains(where: { $0 == selected }) {
                selected = run.stepTraces.first
            }
        }
        .task(id: selected) {
            guard let selected else { session = nil; return }
            let next = StepTraceSession(summary: selected)
            session = next
            stepIndex = 0
            await next.load()
            if let trace = next.trace {
                layer = min(layer, trace.numLayers)
                neuron = min(neuron, trace.layerSizes[layer] - 1)
            }
        }
        .task(id: compareWith) {
            guard let compareWith else { compareSession = nil; return }
            let next = StepTraceSession(summary: compareWith)
            compareSession = next
            await next.load()
        }
    }

    @ViewBuilder
    func content(session: StepTraceSession, trace: StepTrace) -> some View {
        let index = min(stepIndex, trace.steps.count - 1)
        let step = trace.steps[index]
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                LearningHeader(run: run, traces: run.stepTraces, selected: $selected, session: session,
                               trace: trace, stepIndex: $stepIndex, tab: $tab)
                switch tab {
                case .overview:
                    StepOverview(trace: trace, step: step, stepIndex: index, session: session,
                                 traces: run.stepTraces, compareWith: $compareWith, compare: compareSession?.trace)
                case .batch:
                    BatchView(trace: trace, step: step, layer: layer, neuron: neuron)
                case .neuron:
                    NeuronView(trace: trace, step: step, stepIndex: index, layer: $layer, neuron: $neuron)
                }
                Text("Training runs in NumPy on the CPU; a step trace is a re-execution of the run's own steps, checked bit for bit when it was recorded. Observed values are the training code's own; derived values are computed from them and labelled.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// A quiet colour field behind the view, so the glass controls have something to refract.
struct LearningBackdrop: View {
    var body: some View {
        LinearGradient(colors: [Color.indigo.opacity(0.10), Color.teal.opacity(0.06), Color.clear],
                       startPoint: .topLeading, endPoint: .bottomTrailing)
            .ignoresSafeArea()
    }
}

// MARK: - Liquid Glass

extension View {
    /// Liquid Glass on macOS 26 and later; a material elsewhere.
    @ViewBuilder
    func glassPanel(cornerRadius: CGFloat = 16, tint: Color? = nil, interactive: Bool = false) -> some View {
        if #available(macOS 26, *) {
            self.glassEffect(Glass.regular.tint(tint).interactive(interactive), in: .rect(cornerRadius: cornerRadius))
        } else {
            self.background(.regularMaterial, in: RoundedRectangle(cornerRadius: cornerRadius))
        }
    }

    @ViewBuilder
    func glassButton(prominent: Bool = false) -> some View {
        if #available(macOS 26, *) {
            if prominent { self.buttonStyle(.glassProminent) } else { self.buttonStyle(.glass) }
        } else {
            self.buttonStyle(.bordered)
        }
    }

    /// A content section: plain, so the glass stays on the controls layer.
    func sectionCard() -> some View {
        self.padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.background.opacity(0.7), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(.separator.opacity(0.5)))
    }
}

/// Groups glass shapes so they blend and morph together (macOS 26+).
struct GlassGroup<Content: View>: View {
    var spacing: CGFloat = 12
    @ViewBuilder var content: Content

    var body: some View {
        if #available(macOS 26, *) {
            GlassEffectContainer(spacing: spacing) { content }
        } else {
            content
        }
    }
}

// MARK: - header

struct LearningHeader: View {
    let run: RunSummary
    let traces: [StepTraceSummary]
    @Binding var selected: StepTraceSummary?
    let session: StepTraceSession
    let trace: StepTrace
    @Binding var stepIndex: Int
    @Binding var tab: LearningTab

    var body: some View {
        let step = trace.steps[min(stepIndex, trace.steps.count - 1)]
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Text("How the network learns").font(.title2.bold())
                        Text(verbatim: trace.layerSizes.map(String.init).joined(separator: "-"))
                            .font(.title3.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    Text(verbatim: "\(run.name) · \(trace.runId)").font(.caption.monospaced()).foregroundStyle(.secondary)
                    Text(sourceText).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                VerificationBadge(session: session)
            }
            GlassGroup(spacing: 10) {
                HStack(spacing: 10) {
                    Picker(selection: $selected) {
                        ForEach(traces) { summary in
                            Text(TraceLabel.text(summary)).tag(Optional(summary))
                        }
                    } label: { Text("Step trace") }
                    .frame(maxWidth: 360)
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .glassPanel(cornerRadius: 12)

                    Spacer()

                    HStack(spacing: 6) {
                        Button { stepIndex = max(0, stepIndex - 1) } label: { Image(systemName: "chevron.left") }
                            .disabled(stepIndex == 0)
                            .glassButton()
                        VStack(spacing: 0) {
                            Text("Step \(String(step.globalStep))").font(.headline.monospacedDigit())
                            Text("epoch \(step.epoch) · batch \(step.batch) · \(stepIndex + 1) of \(trace.steps.count)")
                                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        .frame(minWidth: 170)
                        Button { stepIndex = min(trace.steps.count - 1, stepIndex + 1) } label: { Image(systemName: "chevron.right") }
                            .disabled(stepIndex >= trace.steps.count - 1)
                            .glassButton()
                    }
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .glassPanel(cornerRadius: 14)

                    Spacer()

                    Picker("View", selection: $tab) {
                        ForEach(LearningTab.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 300)
                }
            }
        }
    }

    var sourceText: LocalizedStringKey {
        let inRun = trace.inRun ? String(localized: "the run performed these steps")
            : String(localized: "a continuation the run never trained")
        switch trace.source["kind"]?.stringValue {
        case "init": return "From the initial weights · \(inRun)"
        default:
            let epoch = trace.source["epochs_completed"]?.intValue ?? 0
            let kind = trace.source["kind"]?.stringValue ?? ""
            return "After checkpoint \(kind) (epoch \(epoch)) · \(inRun)"
        }
    }
}

enum TraceLabel {
    static func text(_ summary: StepTraceSummary) -> String {
        let range = summary.steps == 1 ? "\(summary.firstStep)" : "\(summary.firstStep)–\(summary.lastStep)"
        let source = summary.source == "init" ? String(localized: "initial weights")
            : String(localized: "after \(summary.source) (epoch \(summary.sourceEpoch ?? 0))")
        return String(localized: "\(source) · steps \(range)")
    }
}

struct VerificationBadge: View {
    let session: StepTraceSession

    var body: some View {
        let ok = session.allPassed
        let color: Color = session.verifying ? .secondary : ok ? .green : .red
        HStack(spacing: 8) {
            if session.verifying {
                ProgressView().controlSize(.small)
            } else {
                Image(systemName: ok ? "checkmark.seal.fill" : "xmark.octagon.fill")
            }
            VStack(alignment: .leading, spacing: 1) {
                if session.verifying {
                    Text("Verifying…").font(.callout.bold())
                    Text("float64 recomputation of every stage").font(.caption2)
                } else {
                    Text(ok ? "Verified" : "Verification failed").font(.callout.bold())
                    Text("\(session.passedCount) of \(session.ranCount) float64 checks")
                        .font(.caption2.monospacedDigit())
                }
            }
        }
        .foregroundStyle(color)
        .padding(.horizontal, 12).padding(.vertical, 7)
        .glassPanel(cornerRadius: 20, tint: session.verifying ? nil : color.opacity(0.18))
        .help(Text("Every stage of every step recomputed in float64 (NNLabCore, the Swift port of nnlab.learning.verify): forward, loss, backpropagation, gradient check, optimizer update."))
    }
}

// MARK: - overview

struct StepOverview: View {
    let trace: StepTrace
    let step: TrainingStep
    let stepIndex: Int
    let session: StepTraceSession
    let traces: [StepTraceSummary]
    @Binding var compareWith: StepTraceSummary?
    let compare: StepTrace?

    var body: some View {
        let stats = parameterStats(trace, step)
        let predictions = batchPredictions(trace, step)
        let labels = step.tensors["y"]!.doubles().map { Int($0) }
        let correct = zip(predictions, labels).filter { $0 == $1 }.count
        VStack(alignment: .leading, spacing: 16) {
            GlassGroup(spacing: 14) {
                HStack(spacing: 14) {
                    MetricPill(title: "Loss before the step", value: short(step.loss), caption: "observed")
                    Image(systemName: "arrow.right").foregroundStyle(.secondary)
                    MetricPill(title: "Loss after, same batch", value: short(step.lossAfter), caption: "derived")
                    MetricPill(title: "Change", value: String(format: "%+.1f%%", (step.lossAfter / step.loss - 1) * 100),
                               caption: "derived", tint: step.lossAfter < step.loss ? .green : .orange)
                    MetricPill(title: "Correct in the batch", value: "\(correct) / \(step.size)", caption: "observed")
                    if let t = step.optimizerT {
                        MetricPill(title: "Adam timestep", value: "\(t.before) → \(t.after)", caption: "observed")
                    }
                }
            }
            HStack(alignment: .top, spacing: 16) {
                GradientFlowChart(stats: stats, compare: compareStats, compareName: compareWith.map(TraceLabel.text))
                    .sectionCard()
                if trace.steps.count > 1 {
                    LossAcrossSteps(trace: trace, current: stepIndex).sectionCard()
                }
            }
            .frame(minHeight: 280)
            HStack {
                Text("Compare gradients with").font(.callout)
                Picker("Compare gradients with", selection: $compareWith) {
                    Text("nothing").tag(StepTraceSummary?.none)
                    ForEach(traces.filter { $0.traceId != trace.traceId }) { Text(TraceLabel.text($0)).tag(Optional($0)) }
                }
                .labelsHidden()
                .frame(maxWidth: 360)
            }
            ParameterTable(stats: stats).sectionCard()
            if !session.verifying { CheckSummary(checks: session.checks.filter { $0.stage.hasPrefix("step \(step.index).") }).sectionCard() }
        }
    }

    /// The same step position of the compared trace (its last step if it has fewer).
    var compareStats: [ParameterStats]? {
        guard let compare else { return nil }
        return parameterStats(compare, compare.steps[min(stepIndex, compare.steps.count - 1)])
    }
}

struct MetricPill: View {
    let title: LocalizedStringKey
    let value: String
    let caption: LocalizedStringKey
    var tint: Color? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(verbatim: value).font(.title3.bold().monospacedDigit()).foregroundStyle(tint ?? .primary)
            Text(caption).font(.caption2).foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 14).padding(.vertical, 9)
        .glassPanel(cornerRadius: 16, tint: tint?.opacity(0.12))
    }
}

struct GradientFlowChart: View {
    let stats: [ParameterStats]
    let compare: [ParameterStats]?
    let compareName: String?

    struct Bar: Identifiable {
        let id = UUID()
        let parameter: String
        let series: String
        let value: Double
    }

    var body: some View {
        let current = String(localized: "this trace")
        var bars = stats.map { Bar(parameter: $0.name, series: current, value: $0.gradientNorm) }
        if let compare, let compareName {
            bars += compare.map { Bar(parameter: $0.name, series: compareName, value: $0.gradientNorm) }
        }
        return VStack(alignment: .leading, spacing: 6) {
            Text("Gradient flow: ‖dp‖ per parameter").font(.headline)
            Text("Norm of each parameter's gradient (log scale). Small values in early layers would mean the error barely reaches them.")
                .font(.caption).foregroundStyle(.secondary)
            let positive = bars.map(\.value).filter { $0 > 0 }
            let floor = pow(10, (log10(positive.min() ?? 1)).rounded(.down))
            Chart(bars.filter { $0.value > 0 }) { bar in
                // A log axis has no 0: the bars start at the power of 10 below the smallest norm.
                BarMark(x: .value("Parameter", bar.parameter), yStart: .value("‖dp‖", floor), yEnd: .value("‖dp‖", bar.value))
                    .foregroundStyle(by: .value("Trace", bar.series))
                    .position(by: .value("Trace", bar.series))
            }
            .chartYScale(type: .log)
            .chartLegend(compare == nil ? .hidden : .visible)
        }
    }
}

struct LossAcrossSteps: View {
    let trace: StepTrace
    let current: Int

    struct Point: Identifiable {
        let id = UUID()
        let step: Int
        let series: String
        let loss: Double
    }

    var body: some View {
        let before = String(localized: "before the step"), after = String(localized: "after the step")
        let points = trace.steps.flatMap {
            [Point(step: $0.globalStep, series: before, loss: $0.loss), Point(step: $0.globalStep, series: after, loss: $0.lossAfter)]
        }
        return VStack(alignment: .leading, spacing: 6) {
            Text("Loss of each batch, before and after its step").font(.headline)
            Text("Every step lowers the loss of the batch it saw; the next batch is new data.")
                .font(.caption).foregroundStyle(.secondary)
            Chart {
                ForEach(points) { p in
                    LineMark(x: .value("Step", p.step), y: .value("Loss", p.loss))
                        .foregroundStyle(by: .value("When", p.series))
                    PointMark(x: .value("Step", p.step), y: .value("Loss", p.loss))
                        .foregroundStyle(by: .value("When", p.series))
                        .symbolSize(18)
                }
                RuleMark(x: .value("Step", trace.steps[current].globalStep))
                    .foregroundStyle(.secondary.opacity(0.4))
            }
            .chartYScale(type: .log)
            .chartXScale(domain: trace.steps.first!.globalStep...max(trace.steps.last!.globalStep, trace.steps.first!.globalStep + 1))
            .chartXAxis { AxisMarks { value in AxisGridLine(); AxisValueLabel { if let n = value.as(Int.self) { Text(verbatim: String(n)) } } } }
        }
    }
}

struct ParameterTable: View {
    let stats: [ParameterStats]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("What the step did to each parameter").font(.headline)
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 6) {
                GridRow {
                    Text("Parameter").gridColumnAlignment(.leading)
                    Text(verbatim: "‖dp‖")
                    Text(verbatim: "‖Δp‖")
                    Text(verbatim: "‖Δp‖ / ‖dp‖")
                    Text(verbatim: "‖p‖")
                    Text(verbatim: "‖Δp‖ / ‖p‖")
                }
                .font(.caption.bold()).foregroundStyle(.secondary)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(stats) { s in
                    GridRow {
                        Text(verbatim: s.name).font(.body.monospaced()).gridColumnAlignment(.leading)
                        Text(verbatim: short(s.gradientNorm))
                        Text(verbatim: short(s.updateNorm))
                        Text(verbatim: s.stepPerGradient.map(short) ?? "—")
                        Text(verbatim: short(s.weightNorm))
                        Text(verbatim: s.relativeUpdate.map { String(format: "%.2e", $0) } ?? "—")
                    }
                    .font(.body.monospacedDigit())
                }
            }
            Text("dp: gradient (observed, MLP.backward). Δp: the update, after − before (derived). ‖Δp‖ / ‖dp‖ shows how Adam rescales the gradient per parameter; ‖Δp‖ / ‖p‖ is the relative size of the change.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct CheckSummary: View {
    let checks: [StageCheck]

    /// The stage of the step a check belongs to (names as in nnlab.learning.verify).
    static func category(_ name: String) -> String {
        if name.hasPrefix("L") && (name.hasSuffix(".linear") || name.hasSuffix(".relu")) { return "forward" }
        if name.hasPrefix("loss_after") { return "loss after" }
        if name.hasPrefix("loss") { return "loss" }
        if name == "dlogits" || name.hasPrefix("D") || name.hasPrefix("dW") || name.hasPrefix("db") { return "backprop" }
        if name.hasPrefix("gradcheck") { return "gradcheck" }
        if name.hasPrefix("adam") || name.hasPrefix("sgd") { return "optimizer" }
        if name.hasSuffix(".delta") || name.hasPrefix("delta") { return "update Δ" }
        return name
    }

    var body: some View {
        var groups: [(String, Int, Int, Double)] = []
        for check in checks {
            let kind = Self.category(String(check.stage.split(separator: ".", maxSplits: 1).last ?? ""))
            let ratio = check.ratio ?? 0
            if let i = groups.firstIndex(where: { $0.0 == kind }) {
                groups[i].1 += check.passed == true ? 1 : 0
                groups[i].2 += check.passed == nil ? 0 : 1
                groups[i].3 = max(groups[i].3, ratio)
            } else {
                groups.append((kind, check.passed == true ? 1 : 0, check.passed == nil ? 0 : 1, ratio))
            }
        }
        return VStack(alignment: .leading, spacing: 8) {
            Text("Verification of this step").font(.headline)
            Text("Each stage recomputed in float64 from the trace's own inputs to it; the bar is the largest error as a fraction of its rounding bound (or tolerance).")
                .font(.caption).foregroundStyle(.secondary)
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 190), spacing: 10)], alignment: .leading, spacing: 8) {
                ForEach(groups, id: \.0) { kind, passed, ran, ratio in
                    HStack(spacing: 8) {
                        Image(systemName: passed == ran ? "checkmark.circle.fill" : "xmark.circle.fill")
                            .foregroundStyle(passed == ran ? .green : .red)
                        Text(verbatim: kind).font(.callout.monospaced())
                        Spacer()
                        Gauge(value: min(ratio, 1)) {}.gaugeStyle(.accessoryLinearCapacity).frame(width: 50)
                        Text(verbatim: String(format: "%.2g", ratio)).font(.caption.monospacedDigit()).frame(width: 40, alignment: .trailing)
                    }
                    .help(Text("\(passed) of \(ran) checks passed"))
                }
            }
        }
    }
}

// MARK: - images

/// Signed values as an image: blue for negative, white for 0, red for positive, on a
/// symmetric scale ±max|v| (the scale is chosen here, the values are the trace's).
struct SignedImage: View {
    let values: [Double]
    let rows: Int
    let columns: Int
    /// The value drawn at full colour; nil: max|v| of these values.
    var scale: Double? = nil

    var body: some View {
        if let image = Self.cgImage(values: values, rows: rows, columns: columns, scale: scale) {
            Image(decorative: image, scale: 1).interpolation(.none).resizable()
                .aspectRatio(CGFloat(columns) / CGFloat(rows), contentMode: .fit)
        } else {
            Rectangle().fill(.quaternary)
        }
    }

    static func cgImage(values: [Double], rows: Int, columns: Int, scale: Double? = nil) -> CGImage? {
        guard rows * columns == values.count, rows > 0 else { return nil }
        let scale = scale ?? values.map(abs).max() ?? 0
        var bytes = [UInt8](repeating: 255, count: values.count * 4)
        for (i, v) in values.enumerated() {
            let t = scale > 0 ? v / scale : 0
            let fade = UInt8(max(0, min(255, (255 * (1 - abs(t))).rounded())))
            if t >= 0 { bytes[i * 4] = 255; bytes[i * 4 + 1] = fade; bytes[i * 4 + 2] = fade }
            else { bytes[i * 4] = fade; bytes[i * 4 + 1] = fade; bytes[i * 4 + 2] = 255 }
        }
        return bytes.withUnsafeMutableBytes { buffer in
            CGContext(data: buffer.baseAddress, width: columns, height: rows, bitsPerComponent: 8, bytesPerRow: columns * 4,
                      space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
        }
    }
}

/// How a vector of `count` inputs is laid out: 28×28 for MNIST pixels, otherwise rows
/// of 32 in input order (not an image).
func layout(_ count: Int) -> (rows: Int, columns: Int, isImage: Bool) {
    let side = Int(Double(count).squareRoot())
    if side * side == count && side >= 20 { return (side, side, true) }
    let columns = min(count, 32)
    return ((count + columns - 1) / columns, columns, false)
}

/// Pads a vector to rows × columns (the padding is drawn as 0 and is not a value).
func padded(_ values: [Double], _ shape: (rows: Int, columns: Int, isImage: Bool)) -> [Double] {
    values + [Double](repeating: 0, count: shape.rows * shape.columns - values.count)
}

struct VectorTile: View {
    let title: LocalizedStringKey
    let caption: LocalizedStringKey
    let values: [Double]
    var signed = true
    var size: CGFloat = 132
    var scale: Double? = nil

    var body: some View {
        let shape = layout(values.count)
        VStack(alignment: .leading, spacing: 4) {
            Group {
                if signed {
                    SignedImage(values: padded(values, shape), rows: shape.rows, columns: shape.columns, scale: scale)
                } else {
                    TensorImage(values: padded(values, shape), rows: shape.rows, columns: shape.columns,
                                lo: values.min() ?? 0, hi: values.max() ?? 1)
                }
            }
            .frame(width: size, height: shape.isImage ? size : max(10, size * CGFloat(shape.rows) / CGFloat(shape.columns)))
            .clipShape(RoundedRectangle(cornerRadius: 4))
            .overlay(RoundedRectangle(cornerRadius: 4).stroke(.separator))
            Text(title).font(.caption.bold())
            Text(caption).font(.caption2).foregroundStyle(.secondary)
            Text(verbatim: "max |v| \(short(values.map(abs).max() ?? 0))").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
        }
        .frame(width: size, alignment: .leading)
    }
}

/// One sample of the batch: its input (A0 row) as an image when it is one.
struct SampleThumbnail: View {
    let values: [Double]
    var size: CGFloat = 56

    var body: some View {
        let shape = layout(values.count)
        TensorImage(values: padded(values, shape), rows: shape.rows, columns: shape.columns,
                    lo: values.min() ?? 0, hi: values.max() ?? 1)
            .frame(width: size, height: shape.isImage ? size : max(8, size * CGFloat(shape.rows) / CGFloat(shape.columns)))
            .clipShape(RoundedRectangle(cornerRadius: 3))
    }
}

func rowValues(_ tensor: StepTensor, _ row: Int) -> [Double] {
    let width = tensor.shape[1]
    return Array(tensor.doubles()[(row * width)..<((row + 1) * width)])
}

// MARK: - batch

struct BatchView: View {
    let trace: StepTrace
    let step: TrainingStep
    let layer: Int
    let neuron: Int
    @State private var byLoss = false

    var body: some View {
        let predictions = batchPredictions(trace, step)
        let labels = step.tensors["y"]!.doubles().map { Int($0) }
        let losses = step.tensors["loss_per_sample"]!.doubles()
        let inputs = step.tensors["A0"]!
        let gradient = neuronGradient(trace, step, layer: layer, neuron: neuron)
        let order = byLoss ? Array(losses.indices.sorted { losses[$0] > losses[$1] }) : Array(losses.indices)
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("The batch of step \(step.globalStep)").font(.headline)
                    Text("\(step.size) training samples (rows of the training split). Share: the sample's part of the gradient of neuron \(neuron) in layer \(layer) (derived, set in the Neuron view).")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Toggle("Highest loss first", isOn: $byLoss).toggleStyle(.switch)
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 96), spacing: 10)], spacing: 10) {
                ForEach(order, id: \.self) { s in
                    let ok = predictions[s] == labels[s]
                    VStack(spacing: 3) {
                        SampleThumbnail(values: rowValues(inputs, s), size: 64)
                        Text("label \(labels[s]) · pred \(predictions[s])")
                            .font(.caption2.monospacedDigit()).foregroundStyle(ok ? Color.primary : Color.red)
                        Text(verbatim: "loss \(short(losses[s]))").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        Text(verbatim: "share \(String(format: "%+.1f%%", gradient.shares[s] * 100))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(gradient.shares[s] >= 0 ? Color.orange : Color.blue)
                    }
                    .padding(6)
                    .background(ok ? Color.clear : Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                    .help(Text(verbatim: "row \(step.rows[s]) · source row \(step.sourceRows[s])"))
                }
            }
            .sectionCard()
        }
    }
}

// MARK: - neuron

struct NeuronView: View {
    let trace: StepTrace
    let step: TrainingStep
    let stepIndex: Int
    @Binding var layer: Int
    @Binding var neuron: Int

    var body: some View {
        let width = trace.layerSizes[layer]
        let safeNeuron = min(neuron, width - 1)
        let gradient = neuronGradient(trace, step, layer: layer, neuron: safeNeuron)
        let w = "W\(layer)"
        VStack(alignment: .leading, spacing: 16) {
            NeuronPicker(trace: trace, step: step, layer: $layer, neuron: $neuron)
            HStack(alignment: .top, spacing: 16) {
                VectorTile(title: "Weights before", caption: "observed · \(w).before[:, \(safeNeuron)]",
                           values: neuronColumn(step.tensors["\(w).before"]!, neuron: safeNeuron))
                VectorTile(title: "Gradient", caption: "observed · d\(w)[:, \(safeNeuron)]",
                           values: gradient.weightGradient)
                if trace.optimizerName == "adam" {
                    VectorTile(title: "Adam m after", caption: "observed · m.\(w).after",
                               values: neuronColumn(step.tensors["m.\(w).after"]!, neuron: safeNeuron))
                    VectorTile(title: "Adam v after", caption: "observed · v.\(w).after",
                               values: neuronColumn(step.tensors["v.\(w).after"]!, neuron: safeNeuron), signed: false)
                }
                VectorTile(title: "Update", caption: "derived · \(w).delta[:, \(safeNeuron)]",
                           values: neuronColumn(step.tensors["\(w).delta"]!, neuron: safeNeuron))
            }
            .sectionCard()
            HStack(alignment: .top, spacing: 16) {
                ErrorChart(gradient: gradient, step: step).sectionCard()
                ContributionCheck(gradient: gradient).sectionCard().frame(maxWidth: 360)
            }
            TopContributors(trace: trace, step: step, gradient: gradient).sectionCard()
            if trace.steps.count > 1 {
                NeuronAcrossSteps(trace: trace, layer: layer, neuron: safeNeuron, current: stepIndex).sectionCard()
            }
        }
    }
}

struct NeuronPicker: View {
    let trace: StepTrace
    let step: TrainingStep
    @Binding var layer: Int
    @Binding var neuron: Int

    var body: some View {
        let width = trace.layerSizes[layer]
        let bias = step.tensors["db\(layer)"]!.doubles()
        let scale = bias.map(abs).max() ?? 1
        let columns = min(width, 64)
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Picker("Layer", selection: $layer) {
                    ForEach(1...trace.numLayers, id: \.self) { Text("Layer \($0)").tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .onChange(of: layer) { neuron = min(neuron, trace.layerSizes[layer] - 1) }
                Stepper(value: $neuron, in: 0...(width - 1)) {
                    Text("Neuron \(min(neuron, width - 1)) of \(width)").font(.callout.monospacedDigit())
                }
                .fixedSize()
                .padding(.horizontal, 10).padding(.vertical, 5)
                .glassPanel(cornerRadius: 12)
                Spacer()
                Text("Squares: |db_j| of every neuron of the layer (observed). Click one.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            LazyVGrid(columns: Array(repeating: GridItem(.fixed(14), spacing: 2), count: columns), spacing: 2) {
                ForEach(0..<width, id: \.self) { j in
                    let t = scale > 0 ? abs(bias[j]) / scale : 0
                    RoundedRectangle(cornerRadius: 2)
                        .fill(Color.orange.opacity(0.12 + 0.88 * t))
                        .frame(width: 14, height: 14)
                        .overlay(RoundedRectangle(cornerRadius: 2).stroke(j == neuron ? Color.primary : .clear, lineWidth: 2))
                        .onTapGesture { neuron = j }
                        .help(Text(verbatim: "neuron \(j) · db \(short(bias[j]))"))
                }
            }
        }
        .sectionCard()
    }
}

struct ErrorChart: View {
    let gradient: NeuronGradient
    let step: TrainingStep

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("The neuron's error for each sample").font(.headline)
            Text("D[s, j] = ∂L/∂z_j for sample s (derived from the observed dlogits; for the output layer it is dlogits). Their sum is db_j = \(short(gradient.biasGradient)) (observed).")
                .font(.caption).foregroundStyle(.secondary)
            Chart(Array(gradient.errors.enumerated()), id: \.offset) { s, value in
                BarMark(x: .value("Sample", s), y: .value("D", value))
                    .foregroundStyle(value >= 0 ? Color.orange : Color.blue)
            }
            .frame(height: 170)
        }
    }
}

struct ContributionCheck: View {
    let gradient: NeuronGradient

    var body: some View {
        let check = gradient.sumCheck
        VStack(alignment: .leading, spacing: 8) {
            Label(check.passed == true ? "Contributions add up" : "Contributions do not add up",
                  systemImage: check.passed == true ? "checkmark.seal.fill" : "xmark.octagon.fill")
                .font(.headline)
                .foregroundStyle(check.passed == true ? .green : .red)
            Text("Each sample adds A[s, :]·D[s, j] to the neuron's incoming gradient. Summed over the batch in float64 they must equal the observed dW[:, j] within the rounding bound of the float32 product.")
                .font(.caption).foregroundStyle(.secondary)
            Text(verbatim: "max error \(short(check.maxError ?? 0)) ≤ bound \(short(check.bound ?? 0))")
                .font(.caption.monospacedDigit())
            Text(verbatim: "Σ share = \(String(format: "%.6f", gradient.shares.reduce(0, +)))")
                .font(.caption.monospacedDigit())
        }
    }
}

struct TopContributors: View {
    let trace: StepTrace
    let step: TrainingStep
    let gradient: NeuronGradient

    var body: some View {
        let inputs = step.tensors["A0"]!
        let labels = step.tensors["y"]!.doubles().map { Int($0) }
        let predictions = batchPredictions(trace, step)
        let previous = gradient.layer == 1 ? nil : step.tensors["A\(gradient.layer - 1)"]
        let top = Array(gradient.ranking.prefix(10))
        let shared = top.map { gradient.contributions[$0].map(abs).max() ?? 0 }.max() ?? 0
        VStack(alignment: .leading, spacing: 8) {
            Text("The samples that made up this gradient").font(.headline)
            Text("Ranked by |share| = |⟨c_s, dW[:, j]⟩| / ‖dW[:, j]‖² (derived). c_s is the sample's contribution A[s, :]·D[s, j]; shares sum to 1. Orange pushes the weights along the gradient, blue against it. The contributions share one colour scale, so their sizes compare.")
                .font(.caption).foregroundStyle(.secondary)
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 14) {
                    ForEach(top, id: \.self) { s in
                        VStack(alignment: .leading, spacing: 4) {
                            SampleThumbnail(values: rowValues(inputs, s), size: 84)
                            if let previous {
                                VectorTile(title: "input to the layer", caption: "observed · A\(gradient.layer - 1)",
                                           values: rowValues(previous, s), signed: false, size: 84)
                            }
                            VectorTile(title: "contribution c_s", caption: "derived", values: gradient.contributions[s], size: 84, scale: shared)
                            Text("label \(labels[s]) · pred \(predictions[s])").font(.caption2.monospacedDigit())
                            Text(verbatim: "share \(String(format: "%+.1f%%", gradient.shares[s] * 100))")
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(gradient.shares[s] >= 0 ? Color.orange : Color.blue)
                            Text(verbatim: "D \(short(gradient.errors[s]))").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        .frame(width: 90, alignment: .leading)
                    }
                }
                .padding(.bottom, 6)
            }
        }
    }
}

struct NeuronAcrossSteps: View {
    let trace: StepTrace
    let layer: Int
    let neuron: Int
    let current: Int

    struct Point: Identifiable {
        let id = UUID()
        let step: Int
        let series: String
        let value: Double
    }

    var body: some View {
        let gradientName = String(localized: "‖dW[:, j]‖ gradient")
        let updateName = String(localized: "‖ΔW[:, j]‖ update")
        let points = trace.steps.flatMap { step -> [Point] in
            let g = neuronColumn(step.tensors["dW\(layer)"]!, neuron: neuron)
            let u = neuronColumn(step.tensors["W\(layer).delta"]!, neuron: neuron)
            let norm = { (v: [Double]) in v.reduce(0) { $0 + $1 * $1 }.squareRoot() }
            return [Point(step: step.globalStep, series: gradientName, value: norm(g)),
                    Point(step: step.globalStep, series: updateName, value: norm(u))]
        }.filter { $0.value > 0 }      // a log axis has no 0 (a neuron that was off for the whole batch)
        return VStack(alignment: .leading, spacing: 6) {
            Text("This neuron through the \(trace.steps.count) steps").font(.headline)
            Text("The gradient changes with every batch; Adam's update is steadier, because it divides by the running size of the gradient.")
                .font(.caption).foregroundStyle(.secondary)
            Chart {
                ForEach(points) { p in
                    LineMark(x: .value("Step", p.step), y: .value("Norm", p.value))
                        .foregroundStyle(by: .value("Series", p.series))
                    PointMark(x: .value("Step", p.step), y: .value("Norm", p.value))
                        .foregroundStyle(by: .value("Series", p.series)).symbolSize(16)
                }
                RuleMark(x: .value("Step", trace.steps[current].globalStep)).foregroundStyle(.secondary.opacity(0.4))
            }
            .chartYScale(type: .log)
            .chartXScale(domain: trace.steps.first!.globalStep...max(trace.steps.last!.globalStep, trace.steps.first!.globalStep + 1))
            .chartXAxis { AxisMarks { value in AxisGridLine(); AxisValueLabel { if let n = value.as(Int.self) { Text(verbatim: String(n)) } } } }
            .frame(height: 200)
        }
    }
}

