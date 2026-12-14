import AppKit
import NNLabCore
import SwiftUI

/// A trace and the sample (row) of it that holds the compared input.
struct TraceRow: Sendable {
    let trace: InferenceTrace
    let row: Int
}

struct SendableTrace: Sendable {
    let trace: InferenceTrace
    let row: Int
    init(_ trace: InferenceTrace, _ row: Int) { self.trace = trace; self.row = row }
}

/// Compare: the trace on screen and a second trace of the same input, usually the NumPy
/// reference written by Python. Each stage shows the verify_trace error and its rounding
/// bound for both traces (the Swift port of verify_trace), and the largest difference
/// between the two traces' recorded values.
struct CompareView: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace
    let row: Int
    @State private var reference: TraceRow?
    @State private var searched = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Compare two traces of the same input").font(.title3.bold())
                Text("verify_trace recomputes every stage in float64 from the trace's own inputs and allows a rounding bound that grows with the backend's unit roundoff u: 2⁻¹¹ for float16 on the Neural Engine, 2⁻²⁴ for float32 in NumPy. The ratio is the share of that bound the stage used.")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if let reference {
                    Label {
                        Text(verbatim: "\(reference.trace.backend["name"]?.stringValue ?? "?") · trace \(reference.trace.traceId.prefix(8)) · \(reference.trace.backend["precision"]?.stringValue ?? "")")
                    } icon: { Image(systemName: "doc.on.doc") }
                    .font(.callout.monospaced())
                } else if searched {
                    Text("No second trace of this input in the run's traces folder.").foregroundStyle(.secondary)
                }
                Spacer()
                Button("Choose Reference…", systemImage: "folder") { chooseReference() }
            }
            if reference == nil, searched { missingReferenceHelp }
            if let export = model.engine?.export, export.modelId == trace.model["model_id"]?.stringValue {
                CompareTable(current: TraceRow(trace: trace, row: row), reference: reference, export: export)
            } else {
                Label("Verification needs the export of this trace's model.", systemImage: "info.circle")
                    .foregroundStyle(.secondary)
            }
        }
        .task(id: trace.traceId) {
            searched = false
            reference = await model.findReference(for: TraceRow(trace: trace, row: row))
            searched = true
        }
    }

    @ViewBuilder var missingReferenceHelp: some View {
        let source = trace.input["source"]
        if source?["kind"]?.stringValue == "dataset_sample", let index = source?["index"]?.intValue,
           let split = source?["split"]?.stringValue, let run = model.run {
            VStack(alignment: .leading, spacing: 4) {
                Text("Write the NumPy reference trace for this sample with:").font(.callout)
                Text(verbatim: "PYTHONPATH=src python -m nnlab.infer --run experiments/runs/\(run.directory.lastPathComponent) --split \(split) --index \(index)")
                    .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                Text("then reload the library (⌘R).").font(.caption).foregroundStyle(.secondary)
            }
        } else {
            Text("A NumPy reference can be written by Python for dataset samples only. For this input, the table below shows this trace's own verification.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    func chooseReference() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = String(localized: "Open")
        panel.message = String(localized: "Choose a trace bundle of the same input.")
        if let run = model.run { panel.directoryURL = run.directory.appendingPathComponent("traces") }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let opened = try TraceBundle.read(url)
            if let match = matchingRow(opened, input: TraceRow(trace: trace, row: row)) {
                reference = TraceRow(trace: opened, row: match)
            } else {
                model.show(message: String(localized: "That trace does not contain this input."))
            }
        } catch {
            model.show(message: String(localized: "Could not open the trace: \(String(describing: error))"))
        }
    }
}

/// The row of `candidate` whose raw input equals the input of `input`, if any.
nonisolated func matchingRow(_ candidate: InferenceTrace, input: TraceRow) -> Int? {
    guard candidate.model["model_id"] == input.trace.model["model_id"],
          let a = input.trace.tensors["input"], let b = candidate.tensors["input"],
          let shapeA = a.shape, let shapeB = b.shape, shapeA.dropFirst() == shapeB.dropFirst() else { return nil }
    let width = shapeA.dropFirst().reduce(1, *)
    let x = a.doubles(), y = b.doubles()
    guard (input.row + 1) * width <= x.count else { return nil }
    let wanted = x[(input.row * width)..<((input.row + 1) * width)]
    for r in 0..<(shapeB.first ?? 0) where y[(r * width)..<((r + 1) * width)].elementsEqual(wanted) {
        return r
    }
    return nil
}

struct CompareTable: View {
    let current: TraceRow
    let reference: TraceRow?
    let export: ModelExport

    struct Line: Identifiable {
        let id: String
        let current: StageCheck?
        let reference: StageCheck?
        let difference: TensorDifference?
    }

    static func output(of stage: String) -> String? {
        if stage == "model.input" { return "a0" }
        if stage == "post.softmax" { return "probabilities" }
        if stage == "post.argmax" { return "prediction" }
        let parts = stage.split(separator: ".")
        guard parts.count == 2, parts[0].hasPrefix("L"), let layer = Int(parts[0].dropFirst()) else { return nil }
        return parts[1] == "linear" ? "z\(layer)" : "a\(layer)"
    }

    var body: some View {
        let lines = makeLines()
        let currentName = current.trace.backend["name"]?.stringValue ?? "?"
        let referenceName = reference?.trace.backend["name"]?.stringValue ?? "—"
        VStack(alignment: .leading, spacing: 8) {
            Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 6) {
                GridRow {
                    Text("Stage").gridColumnAlignment(.leading)
                    Text("\(currentName): error").gridColumnAlignment(.trailing)
                    Text("bound")
                    Text("ratio")
                    Text("share of the bound (log scale)").gridColumnAlignment(.leading)
                    Text("\(referenceName): ratio")
                    Text("max |difference|")
                }
                .font(.caption.bold()).foregroundStyle(.secondary)
                ForEach(lines) { line in
                    GridRow {
                        HStack(spacing: 4) {
                            status(line.current?.passed)
                            Text(verbatim: line.id).font(.callout.monospaced())
                        }
                        .gridColumnAlignment(.leading)
                        Text(verbatim: format(line.current?.maxError))
                        Text(verbatim: format(line.current?.bound))
                        Text(verbatim: ratio(line.current?.ratio)).bold()
                        RatioBar(ratio: line.current?.ratio, reference: line.reference?.ratio)
                            .frame(width: 180, height: 14)
                            .gridColumnAlignment(.leading)
                        HStack(spacing: 4) {
                            if reference != nil { status(line.reference?.passed) }
                            Text(verbatim: reference == nil ? "—" : ratio(line.reference?.ratio))
                        }
                        Text(verbatim: line.difference.map { format($0.maxAbs) } ?? "—")
                    }
                    .font(.callout.monospacedDigit())
                }
            }
            HStack(spacing: 16) {
                Label(currentName, systemImage: "rectangle.fill").foregroundStyle(Color.accentColor)
                if reference != nil {
                    Label(referenceName, systemImage: "rectangle.fill").foregroundStyle(.gray)
                }
                Text("Errors and bounds are from the Swift port of verify_trace; they equal Python's to about 1e-8 relative.")
                    .foregroundStyle(.secondary)
            }
            .font(.caption)
            if let reference {
                OutcomeComparison(current: current, reference: reference)
            }
        }
    }

    func makeLines() -> [Line] {
        let mine = (try? verifyTrace(current.trace, modelId: export.modelId, layerSizes: export.layerSizes,
                                     params: export.params)) ?? []
        let theirs = reference.flatMap {
            try? verifyTrace($0.trace, modelId: export.modelId, layerSizes: export.layerSizes, params: export.params)
        } ?? []
        let outputs = mine.compactMap { Self.output(of: $0.stage) }
        let differences = reference.map {
            compareTraces(current.trace, rowA: current.row, $0.trace, rowB: $0.row, tensors: outputs)
        } ?? []
        return mine.map { check in
            let output = Self.output(of: check.stage)
            return Line(id: check.stage, current: check, reference: theirs.first { $0.stage == check.stage },
                        difference: differences.first { $0.tensor == output })
        }
    }

    @ViewBuilder func status(_ passed: Bool?) -> some View {
        switch passed {
        case true?: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case false?: Image(systemName: "xmark.octagon.fill").foregroundStyle(.red)
        case nil: Image(systemName: "questionmark.circle").foregroundStyle(.secondary)
        }
    }

    func format(_ v: Double?) -> String {
        guard let v else { return "—" }
        if v == 0 { return "0" }
        return v.formatted(.number.notation(.scientific).precision(.significantDigits(3)))
    }

    func ratio(_ v: Double?) -> String {
        guard let v else { return "—" }
        return v.formatted(.number.notation(.scientific).precision(.significantDigits(2)))
    }
}

/// Ratios on a log scale from 1e-6 (left) to 1 (right, the bound).
struct RatioBar: View {
    let ratio: Double?
    let reference: Double?

    static func position(_ r: Double) -> Double { min(max((log10(max(r, 1e-6)) + 6) / 6, 0), 1) }

    var body: some View {
        GeometryReader { geometry in
            let w = geometry.size.width, h = geometry.size.height
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 2).fill(.quaternary)
                if let reference {
                    Rectangle().fill(.gray).frame(width: max(2, w * Self.position(reference)), height: h * 0.35)
                        .offset(y: h * 0.3)
                }
                if let ratio {
                    Rectangle().fill(ratio > 1 ? Color.red : Color.accentColor)
                        .frame(width: max(2, w * Self.position(ratio)), height: h * 0.45)
                        .offset(y: -h * 0.2)
                }
            }
        }
        .help(Text("log scale: 1e-6 … 1"))
    }
}

/// Prediction and the top probabilities of both traces.
struct OutcomeComparison: View {
    let current: TraceRow
    let reference: TraceRow

    var body: some View {
        HStack(alignment: .top, spacing: 30) {
            column(current)
            column(reference)
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }

    func column(_ item: TraceRow) -> some View {
        let width = item.trace.tensors["probabilities"]?.shape?.last ?? 0
        let all = item.trace.tensors["probabilities"]?.doubles() ?? []
        let p = width > 0 && (item.row + 1) * width <= all.count ? Array(all[(item.row * width)..<((item.row + 1) * width)]) : []
        let top = p.indices.sorted { p[$0] > p[$1] }.prefix(3)
        return VStack(alignment: .leading, spacing: 3) {
            Text(verbatim: "\(item.trace.backend["name"]?.stringValue ?? "?") (\(item.trace.backend["precision"]?.stringValue ?? ""))")
                .font(.caption.bold())
            ForEach(Array(top), id: \.self) { k in
                Text(verbatim: "\(k): \(p[k].formatted(.number.precision(.fractionLength(6))))")
                    .font(.callout.monospacedDigit())
            }
        }
    }
}
