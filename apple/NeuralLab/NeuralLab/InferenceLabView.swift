import Charts
import NNLabCore
import SwiftUI

struct InferenceLabView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        VStack(spacing: 0) {
            HeaderBar()
            Divider()
            HStack(alignment: .top, spacing: 0) {
                InputPanel()
                    .frame(width: model.detailMode == .lab ? 320 : 250)
                    .padding(16)
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        if let trace = model.trace {
                            let rows = trace.tensors["input"]?.shape?.first ?? 1
                            let row = min(model.traceRow, max(rows - 1, 0))
                            if rows > 1 {
                                Stepper(value: $model.traceRow, in: 0...(rows - 1)) {
                                    Text("Sample \(row + 1) of \(rows) in this trace")
                                }
                                .frame(maxWidth: 320)
                            }
                            switch model.detailMode {
                            case .lab:
                                PipelineSection(trace: trace, row: row)
                                OutputSection(trace: trace, row: row)
                            case .network:
                                NetworkView(trace: trace, row: row)
                                TraceFooter(trace: trace)
                            case .replay:
                                ReplayView(trace: trace, row: row)
                            case .compare:
                                CompareView(trace: trace, row: row)
                                TraceFooter(trace: trace)
                            }
                        } else {
                            ContentUnavailableView("No inference yet", systemImage: "scribble.variable",
                                                   description: Text("Draw a digit or pick a validation sample."))
                                .frame(maxWidth: .infinity, minHeight: 400)
                        }
                    }
                    .padding(20)
                }
            }
        }
    }
}

struct HeaderBar: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: model.run?.name ?? "—").font(.headline)
                if let export = model.selectedExport {
                    Text(verbatim: "\(model.run?.architecture ?? "") · \(export.modelId.prefix(19))…")
                        .font(.caption.monospaced()).foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
            }
            Spacer()
            Picker("View", selection: $model.detailMode) {
                Label("Inference", systemImage: "waveform.path.ecg").tag(AppModel.DetailMode.lab)
                Label("Network", systemImage: "point.3.connected.trianglepath.dotted").tag(AppModel.DetailMode.network)
                Label("Replay", systemImage: "play.square.stack").tag(AppModel.DetailMode.replay)
                Label("Compare", systemImage: "square.split.2x1").tag(AppModel.DetailMode.compare)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            Spacer()
            if let evidence = model.trace?.backend["device_evidence"] ?? model.engine?.evidence {
                EvidenceBadge(level: evidence["level"]?.stringValue ?? "?", detail: evidence["detail"]?.stringValue ?? "")
            }
        }
        .padding(.horizontal, 20).padding(.vertical, 12)
    }
}

struct InputPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 14) {
            Picker("Input", selection: $model.inputSource) {
                Text("Draw").tag(AppModel.InputSource.drawing)
                Text("Validation").tag(AppModel.InputSource.sample)
                Text("Trace file").tag(AppModel.InputSource.traceFile)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .onChange(of: model.inputSource) { _, source in
                switch source {
                case .drawing: model.classifyDrawing()
                case .sample: model.classifySample()
                case .traceFile: break
                }
            }

            switch model.inputSource {
            case .drawing:
                DrawingCanvas()
                HStack {
                    Button("Clear", systemImage: "trash") { model.clearDrawing() }
                        .keyboardShortcut(.delete, modifiers: [])
                    Spacer()
                }
                Text("The drawing is scaled into a 20×20 box and centred by its centre of mass in 28×28, like MNIST digits (mnist-com-v1). Drawn digits are not MNIST samples, so expect lower accuracy.")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            case .sample:
                SamplePicker()
            case .traceFile:
                VStack(alignment: .leading, spacing: 10) {
                    Button("Open Trace Bundle…", systemImage: "doc.viewfinder") { model.openTraceBundle() }
                    Text("Shows a saved trace as recorded, from Python (NumPy reference) or from this app. Nothing is recomputed.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer()
        }
    }
}

struct SamplePicker: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        if let samples = model.samples {
            VStack(alignment: .leading, spacing: 10) {
                Stepper(value: $model.sampleIndex, in: 0...(samples.count - 1)) {
                    Text("Sample \(model.sampleIndex) of \(samples.count)")
                        .monospacedDigit()
                }
                .onChange(of: model.sampleIndex) { model.classifySample() }
                Text("Label \(samples.labels[model.sampleIndex])").font(.title3.bold())
                HStack {
                    Button("Random", systemImage: "shuffle") { model.randomSample() }
                    Button("Next error", systemImage: "xmark.octagon") { model.nextMisclassified() }
                }
                Text("Validation split only; the test split is never shown in the app.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        } else {
            VStack(alignment: .leading, spacing: 6) {
                Text("This export has no validation samples. Add them with:")
                    .font(.callout)
                Text(verbatim: "PYTHONPATH=src python -m nnlab.export.samples <export>")
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
            }
        }
    }
}

struct PipelineSection: View {
    let trace: InferenceTrace
    let row: Int

    var body: some View {
        let steps = trace.input["preprocessing"]?.arrayValue ?? []
        VStack(alignment: .leading, spacing: 10) {
            Text("From pixels to the model input").font(.title3.bold())
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 112), alignment: .top)], alignment: .leading, spacing: 14) {
                if let input = trace.tensors["input"] {
                    StageImage(title: "input", subtitle: "\(input.dtype?.rawValue ?? "")", tensor: input, row: row)
                }
                ForEach(Array(steps.enumerated()), id: \.offset) { k, step in
                    if let tensor = trace.tensors["pre.\(k + 1)"] {
                        StageImage(title: "pre.\(k + 1)", subtitle: Self.describe(step), tensor: tensor, row: row)
                    }
                }
                if let a0 = trace.tensors["a0"] {
                    StageImage(title: "a0", subtitle: String(localized: "model input (\(trace.backend["precision"]?.stringValue ?? ""))"),
                               tensor: a0, row: row)
                }
            }
            Text("Every image shows the trace's own values; only the grey scale (black = min, white = max of the image) is chosen for display. a0 is the input as the float16 program received it.")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    static func describe(_ step: JSONValue) -> String {
        let name = step["name"]?.stringValue ?? "?"
        let params = step["params"]?.objectValue ?? [:]
        switch name {
        case "to_float":
            let scale = params["scale"]?.doubleValue ?? 1
            return "to_float ×\(scale.formatted(.number.precision(.significantDigits(4))))"
        case "normalize":
            let mean = params["mean"]?.doubleValue ?? 0, std = params["std"]?.doubleValue ?? 1
            return "(x − \(mean.formatted(.number.precision(.significantDigits(4))))) / \(std.formatted(.number.precision(.significantDigits(4))))"
        default:
            return name
        }
    }
}

struct OutputSection: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace
    let row: Int

    var body: some View {
        let classes = trace.tensors["probabilities"]?.shape?.last ?? 10
        let probabilities = rowValues("probabilities", classes)
        let logits = rowValues(trace.output["logits"]?.stringValue ?? "z3", classes)
        let prediction = Int(rowValues("prediction", 1).first ?? -1)
        let label = trace.tensors["input"]?.shape?.first == 1 ? model.traceLabel : nil

        VStack(alignment: .leading, spacing: 12) {
            Text("Output").font(.title3.bold())
            HStack(alignment: .top, spacing: 28) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Prediction").font(.caption).foregroundStyle(.secondary)
                    Text(verbatim: "\(prediction)").font(.system(size: 64, weight: .bold, design: .rounded))
                    if let p = probabilities[safe: prediction] {
                        Text(verbatim: p.formatted(.percent.precision(.fractionLength(1)))).font(.title3.monospacedDigit())
                    }
                    if let label {
                        Label(label == prediction ? "Correct (label \(label))" : "Wrong (label \(label))",
                              systemImage: label == prediction ? "checkmark.circle.fill" : "xmark.circle.fill")
                            .foregroundStyle(label == prediction ? .green : .red)
                    }
                }
                .frame(width: 170, alignment: .leading)

                Chart(Array(probabilities.enumerated()), id: \.offset) { k, p in
                    BarMark(x: .value("Class", "\(k)"), y: .value("Probability", p))
                        .foregroundStyle(k == prediction ? Color.accentColor : Color.secondary.opacity(0.45))
                }
                .chartYScale(domain: 0...1)
                .chartYAxisLabel { Text("Probability") }
                .frame(height: 200)
            }
            RankingTable(probabilities: probabilities, logits: logits, ranking: rowValues("ranking", classes).map { Int($0) })
            TraceFooter(trace: trace)
        }
    }

    func rowValues(_ id: String, _ width: Int) -> [Double] {
        guard let all = trace.tensors[id]?.doubles(), (row + 1) * width <= all.count else { return [] }
        return Array(all[(row * width)..<((row + 1) * width)])
    }
}

/// The top classes in the trace's own ranking, with probability and logit.
struct RankingTable: View {
    let probabilities: [Double]
    let logits: [Double]
    let ranking: [Int]

    var body: some View {
        Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 4) {
            GridRow {
                Text("Rank").gridColumnAlignment(.leading)
                Text("Class")
                Text("Probability")
                Text("Logit (z3)")
            }
            .font(.caption.bold()).foregroundStyle(.secondary)
            ForEach(Array(ranking.prefix(3).enumerated()), id: \.offset) { rank, k in
                GridRow {
                    Text(verbatim: "\(rank + 1)").gridColumnAlignment(.leading)
                    Text(verbatim: "\(k)").bold()
                    Text(verbatim: probabilities[safe: k].map { $0.formatted(.percent.precision(.fractionLength(2))) } ?? "—")
                    Text(verbatim: logits[safe: k].map { $0.formatted(.number.precision(.fractionLength(3))) } ?? "—")
                }
                .font(.callout.monospacedDigit())
            }
        }
    }
}

struct TraceFooter: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace

    var body: some View {
        let timing = trace.timing
        HStack(alignment: .firstTextBaseline, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: "\(model.traceOrigin ?? "") · trace \(trace.traceId.prefix(8)) · \(trace.backend["name"]?.stringValue ?? "?") · \(trace.backend["compute_units"]?.stringValue ?? "—")")
                    .font(.caption.monospaced())
                Text("Model pass \(micro(timing["model_pass_ns"])) µs · preprocessing \(micro(timing["preprocess_ns"])) µs · postprocessing \(micro(timing["postprocess_ns"])) µs")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                if let saved = model.savedBundle {
                    Text("Saved to \(saved.path(percentEncoded: false))").font(.caption).foregroundStyle(.green)
                        .textSelection(.enabled)
                }
            }
            Spacer()
            Button("Save Trace", systemImage: "square.and.arrow.down") { model.saveTrace() }
                .disabled(model.run == nil || model.savedBundle != nil || model.inputSource == .traceFile)
                .keyboardShortcut("s")
        }
        .padding(10)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
    }

    func micro(_ value: JSONValue?) -> String {
        guard let ns = value?.doubleValue else { return "—" }
        return (ns / 1000).formatted(.number.precision(.fractionLength(0)))
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
