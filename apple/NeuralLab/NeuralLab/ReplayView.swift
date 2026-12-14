import NNLabCore
import SwiftUI

/// Step replay: walks the trace's stage list exactly in its recorded order and shows each
/// stage's inputs and outputs. The model ran in one pass, so this replays a single
/// recorded pass; nothing is recomputed and no stage is invented.
struct ReplayView: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace
    let row: Int
    @State private var playing = false
    static let interval: Duration = .milliseconds(900)

    var body: some View {
        @Bindable var model = model
        let stages = trace.stages
        let index = min(model.replayStage, max(stages.count - 1, 0))
        let sizes = trace.model["spec"]?["layer_sizes"]?.arrayValue?.compactMap { value -> Int? in value.intValue.map { Int($0) } } ?? []
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Replay of one recorded pass").font(.title3.bold())
                Text("The stages are shown in the order the trace records them. The model itself ran in a single call (see the model pass time); this replay only steps through its recorded values.")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if stages.isEmpty {
                Text("This trace records no stages.").foregroundStyle(.secondary)
            } else {
                controls(count: stages.count, index: index)
                if sizes.count >= 2 {
                    let stage = stages[index]
                    NetworkCanvas(trace: trace, sizes: sizes, row: row, contributions: nil,
                                  selection: .constant(nil),
                                  highlight: (Set(stage.inputs), Set(stage.outputs)))
                        .frame(height: 260)
                        .allowsHitTesting(false)
                }
                HStack(alignment: .top, spacing: 20) {
                    StageList(stages: stages, current: index) { model.replayStage = $0; playing = false }
                        .frame(width: 250)
                    StageCard(trace: trace, stage: stages[index], row: row)
                }
            }
        }
        .task(id: playing) {
            guard playing else { return }
            while playing, !Task.isCancelled {
                try? await Task.sleep(for: Self.interval)
                guard playing else { break }
                if model.replayStage + 1 < trace.stages.count {
                    model.replayStage += 1
                } else {
                    playing = false
                }
            }
        }
        .onChange(of: trace.traceId) { playing = false }
    }

    func controls(count: Int, index: Int) -> some View {
        HStack(spacing: 10) {
            Button("First stage", systemImage: "backward.end.fill") { model.replayStage = 0; playing = false }
                .disabled(index == 0)
            Button("Previous stage", systemImage: "backward.frame.fill") { model.replayStage = max(index - 1, 0); playing = false }
                .disabled(index == 0)
                .keyboardShortcut(.leftArrow, modifiers: [])
            Button(playing ? "Pause" : "Play", systemImage: playing ? "pause.fill" : "play.fill") {
                if !playing && index == count - 1 { model.replayStage = 0 }
                playing.toggle()
            }
            .keyboardShortcut(.space, modifiers: [])
            Button("Next stage", systemImage: "forward.frame.fill") { model.replayStage = min(index + 1, count - 1); playing = false }
                .disabled(index == count - 1)
                .keyboardShortcut(.rightArrow, modifiers: [])
            Button("Last stage", systemImage: "forward.end.fill") { model.replayStage = count - 1; playing = false }
                .disabled(index == count - 1)
            Text("Stage \(index + 1) of \(count)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            Spacer()
            HStack(spacing: 12) {
                Label("inputs", systemImage: "square.dashed").foregroundStyle(.cyan)
                Label("outputs", systemImage: "square").foregroundStyle(.green)
            }
            .labelStyle(.titleAndIcon)
            .font(.caption)
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.borderless)
        .imageScale(.large)
    }
}

struct StageList: View {
    let stages: [Stage]
    let current: Int
    let select: (Int) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(stages.enumerated()), id: \.offset) { k, stage in
                Button {
                    select(k)
                } label: {
                    HStack {
                        Text(verbatim: "\(k + 1)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            .frame(width: 20, alignment: .trailing)
                        Text(verbatim: stage.id).font(.callout.monospaced())
                        Spacer()
                        Text(verbatim: stage.kind).font(.caption2).foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 6).padding(.vertical, 3)
                    .background(k == current ? Color.accentColor.opacity(0.3) : .clear, in: RoundedRectangle(cornerRadius: 4))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }
}

/// One stage: its kind, note and recorded duration, and every input and output tensor
/// of the replayed sample as an image (28×28), a strip of values, or a parameter reference.
struct StageCard: View {
    let trace: InferenceTrace
    let stage: Stage
    let row: Int

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                Text(verbatim: stage.id).font(.title3.monospaced().bold())
                Text(verbatim: stage.kind).font(.callout).foregroundStyle(.secondary)
                if let layer = stage.layer { Text("layer \(layer)").font(.callout).foregroundStyle(.secondary) }
                Spacer()
                if let ns = stage.durationNs {
                    Text("\((Double(ns) / 1000).formatted(.number.precision(.fractionLength(1)))) µs recorded")
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                } else {
                    Text("no separate duration recorded").font(.caption).foregroundStyle(.secondary)
                }
            }
            if let note = stage.note { Text(verbatim: note).font(.caption).foregroundStyle(.secondary) }
            HStack(alignment: .top, spacing: 18) {
                if !stage.inputs.isEmpty {
                    column(title: Text("Inputs"), ids: stage.inputs, color: .cyan)
                    Image(systemName: "arrow.right").foregroundStyle(.secondary).padding(.top, 40)
                }
                column(title: Text("Outputs"), ids: stage.outputs, color: .green)
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }

    func column(title: Text, ids: [String], color: Color) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            title.font(.caption.bold()).foregroundStyle(color)
            ForEach(ids, id: \.self) { id in TensorPreview(trace: trace, id: id, row: row) }
        }
    }
}

struct TensorPreview: View {
    let trace: InferenceTrace
    let id: String
    let row: Int

    var body: some View {
        if let tensor = trace.tensors[id] {
            switch tensor.availability {
            case .observed, .derived:
                let shape = tensor.shape ?? []
                let width = shape.dropFirst().reduce(1, *)
                let all = tensor.doubles()
                let values = width > 0 && (row + 1) * width <= all.count ? Array(all[(row * width)..<((row + 1) * width)]) : []
                let side = Int(Double(values.count).squareRoot())
                VStack(alignment: .leading, spacing: 3) {
                    if side * side == values.count, side >= 20 {
                        TensorImage(values: values, rows: side, columns: side,
                                    lo: values.min() ?? 0, hi: values.max() ?? 1)
                            .frame(width: 84, height: 84)
                            .clipShape(RoundedRectangle(cornerRadius: 3))
                    } else if values.count > 1 {
                        // rows of 32 values, so a layer reads as a band, not a hairline
                        let columns = values.count % 32 == 0 ? 32 : values.count
                        DivergingImage(values: values, rows: values.count / columns, columns: columns)
                            .frame(width: columns == 32 ? 192 : CGFloat(values.count) * 14)
                            .clipShape(RoundedRectangle(cornerRadius: 2))
                    }
                    Text(verbatim: "\(id)  \(tensor.dtype?.rawValue ?? "") \(shape)").font(.caption.monospaced())
                    if values.count == 1 {
                        Text(verbatim: values[0].formatted()).font(.callout.monospacedDigit().bold())
                    } else if let lo = values.min(), let hi = values.max() {
                        Text(verbatim: "[\(lo.formatted(.number.precision(.significantDigits(4)))), \(hi.formatted(.number.precision(.significantDigits(4))))]")
                            .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
            case .parameter:
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: "\(id)  \(tensor.dtype?.rawValue ?? "") \(tensor.shape ?? [])").font(.caption.monospaced())
                    Text("parameter, not stored in the trace").font(.caption2).foregroundStyle(.secondary)
                }
            case .unavailable:
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: id).font(.caption.monospaced())
                    Text("unavailable: \(tensor.reason ?? "")").font(.caption2).foregroundStyle(.orange)
                }
            }
        } else {
            Text(verbatim: "\(id) — not in this trace").font(.caption.monospaced()).foregroundStyle(.orange)
        }
    }
}
