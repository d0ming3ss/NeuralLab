import Charts
import NNLabCore
import SwiftUI

/// A neuron of a layer: `layer` 1...L, `neuron` its index in z_layer.
struct NeuronRef: Hashable {
    let layer: Int
    let neuron: Int
}

/// Colour scales. The values come from the trace; only the mapping to colour is chosen here.
enum ColorScale {
    /// Diverging: blue for negative, orange for positive, black at zero; |v| / limit sets the brightness.
    static func diverging(_ v: Double, limit: Double) -> Color {
        guard limit > 0, v.isFinite else { return Color(white: 0.12) }
        let t = min(abs(v) / limit, 1)
        return v < 0 ? Color(red: 0.12 + 0.05 * t, green: 0.12 + 0.45 * t, blue: 0.12 + 0.85 * t)
                     : Color(red: 0.12 + 0.86 * t, green: 0.12 + 0.48 * t, blue: 0.12 + 0.02 * t)
    }

    /// Sequential for non-negative activations: black to yellow.
    static func sequential(_ v: Double, limit: Double) -> Color {
        guard limit > 0, v.isFinite else { return Color(white: 0.12) }
        let t = min(max(v / limit, 0), 1)
        return Color(red: 0.12 + 0.86 * t, green: 0.12 + 0.78 * t, blue: 0.12 + 0.18 * t)
    }

    static func rgb(_ v: Double, limit: Double) -> (UInt8, UInt8, UInt8) {
        let resolved = NSColor(diverging(v, limit: limit)).usingColorSpace(.deviceRGB) ?? .black
        return (UInt8(resolved.redComponent * 255), UInt8(resolved.greenComponent * 255), UInt8(resolved.blueComponent * 255))
    }
}

/// A grid of values coloured with the diverging scale (for weights and contributions).
struct DivergingImage: View {
    let values: [Double]
    let rows: Int
    let columns: Int

    var body: some View {
        let limit = values.lazy.map(abs).max() ?? 0
        if let image = Self.cgImage(values: values, rows: rows, columns: columns, limit: limit) {
            Image(decorative: image, scale: 1).interpolation(.none).resizable()
                .aspectRatio(CGFloat(columns) / CGFloat(rows), contentMode: .fit)
        } else {
            Rectangle().fill(.quaternary)
        }
    }

    static func cgImage(values: [Double], rows: Int, columns: Int, limit: Double) -> CGImage? {
        guard rows * columns == values.count, rows > 0 else { return nil }
        var bytes = [UInt8]()
        bytes.reserveCapacity(values.count * 4)
        for v in values {
            let (r, g, b) = ColorScale.rgb(v, limit: limit)
            bytes += [r, g, b, 255]
        }
        return bytes.withUnsafeMutableBytes { buffer in
            CGContext(data: buffer.baseAddress, width: columns, height: rows, bitsPerComponent: 8,
                      bytesPerRow: columns * 4, space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
        }
    }
}

/// Where the cells of each block sit inside the network canvas.
struct NetworkLayout {
    struct Block {
        enum Kind { case input, z, a, probabilities }
        let kind: Kind
        let layer: Int
        let count: Int
        let rows: Int
        let columns: Int
        let origin: CGPoint
        let cell: CGFloat

        func frame(_ index: Int) -> CGRect {
            let r = index / columns, c = index % columns
            return CGRect(x: origin.x + CGFloat(c) * cell, y: origin.y + CGFloat(r) * cell, width: cell, height: cell)
        }

        var size: CGSize { CGSize(width: CGFloat(columns) * cell, height: CGFloat(rows) * cell) }

        func index(at point: CGPoint) -> Int? {
            let c = Int((point.x - origin.x) / cell), r = Int((point.y - origin.y) / cell)
            guard point.x >= origin.x, point.y >= origin.y, c < columns, r < rows else { return nil }
            let i = r * columns + c
            return i < count ? i : nil
        }
    }

    let blocks: [Block]
    static let labelHeight: CGFloat = 34

    /// Grid shape of a layer of `n` neurons: square images for square counts (28×28),
    /// otherwise about twice as tall as wide.
    static func grid(_ n: Int) -> (rows: Int, columns: Int) {
        let side = Int(Double(n).squareRoot())
        if side * side == n, n > 16 { return (side, side) }
        let columns = max(1, Int((Double(n) / 2).squareRoot().rounded(.up)))
        return ((n + columns - 1) / columns, columns)
    }

    init(sizes: [Int], hasActivation: [Bool], in size: CGSize) {
        let gap: CGFloat = 26, inner: CGFloat = 8, barWidth: CGFloat = 70
        let height = size.height - Self.labelHeight - 8
        let inputGrid = Self.grid(sizes[0])
        var hidden: [(rows: Int, columns: Int)] = sizes.dropFirst().map { Self.grid($0) }
        hidden[hidden.count - 1] = (sizes.last!, 1)
        let maxRows = CGFloat(hidden.map(\.rows).max() ?? 1)
        let hiddenColumns = zip(hidden, hasActivation).reduce(0) { $0 + $1.0.columns * ($1.1 ? 2 : 1) }
        let blockCount = CGFloat(1 + zip(hidden, hasActivation).reduce(0) { $0 + ($1.1 ? 2 : 1) } + 1)
        var inputCell = min(height / CGFloat(inputGrid.rows), size.width * 0.24 / CGFloat(inputGrid.columns))
        let remaining = size.width - CGFloat(inputGrid.columns) * inputCell - gap * blockCount - barWidth
        var cell = min(height / maxRows, max(remaining, 0) / CGFloat(max(hiddenColumns, 1)), 26)
        cell = max(cell.rounded(.down), 3)
        inputCell = max(inputCell.rounded(.down), 2)

        var blocks: [Block] = []
        var x: CGFloat = 0
        func add(_ kind: Block.Kind, layer: Int, count: Int, grid: (rows: Int, columns: Int), cell: CGFloat) {
            let blockHeight = CGFloat(grid.rows) * cell
            let y = Self.labelHeight + max(0, (height - blockHeight) / 2)
            blocks.append(Block(kind: kind, layer: layer, count: count, rows: grid.rows, columns: grid.columns,
                                origin: CGPoint(x: x, y: y), cell: cell))
            x += CGFloat(grid.columns) * cell
        }
        add(.input, layer: 0, count: sizes[0], grid: inputGrid, cell: inputCell)
        for (k, grid) in hidden.enumerated() {
            x += gap
            add(.z, layer: k + 1, count: sizes[k + 1], grid: grid, cell: cell)
            if hasActivation[k] {
                x += inner
                add(.a, layer: k + 1, count: sizes[k + 1], grid: grid, cell: cell)
            }
        }
        x += gap
        let out = hidden[hidden.count - 1]
        blocks.append(Block(kind: .probabilities, layer: sizes.count - 1, count: sizes.last!, rows: out.rows,
                            columns: 1, origin: CGPoint(x: x, y: blocks.last!.origin.y), cell: cell))
        self.blocks = blocks
    }

    func block(_ kind: Block.Kind, layer: Int) -> Block? { blocks.first { $0.kind == kind && $0.layer == layer } }
}

/// The whole network for one sample of the trace: a0 as an image, then z and a of every
/// layer as grids coloured by their recorded values, the logits and the probabilities.
/// For the selected neuron, its strongest incoming contributions (derived) are drawn.
struct NetworkCanvas: View {
    let trace: InferenceTrace
    let sizes: [Int]
    let row: Int
    let contributions: Contributions?
    @Binding var selection: NeuronRef?
    /// Tensor ids of the replayed stage: its inputs and outputs are outlined, every
    /// other block is dimmed. nil: no replay.
    var highlight: (inputs: Set<String>, outputs: Set<String>)? = nil
    static let shownConnections = 16

    var body: some View {
        let layers = layerValues(trace: trace, numLayers: sizes.count - 1, sample: row)
        let input = rowValues("a0", sizes[0])
        let probabilities = rowValues("probabilities", sizes.last!)
        GeometryReader { geometry in
            let layout = NetworkLayout(sizes: sizes, hasActivation: layers.map { $0.a != nil }, in: geometry.size)
            Canvas { context, _ in
                draw(context: &context, layout: layout, layers: layers, input: input, probabilities: probabilities)
            }
            .contentShape(Rectangle())
            .onTapGesture(coordinateSpace: .local) { point in
                for block in layout.blocks where block.kind == .z || block.kind == .a || block.kind == .probabilities {
                    if let i = block.index(at: point) {
                        let ref = NeuronRef(layer: block.layer, neuron: i)
                        selection = selection == ref ? nil : ref
                        return
                    }
                }
            }
            .accessibilityElement()
            .accessibilityLabel(Text("Network"))
        }
    }

    func rowValues(_ id: String, _ width: Int) -> [Double] {
        guard let all = trace.tensors[id]?.doubles(), (row + 1) * width <= all.count else { return [] }
        return Array(all[(row * width)..<((row + 1) * width)])
    }

    func draw(context: inout GraphicsContext, layout: NetworkLayout, layers: [LayerValues], input: [Double],
              probabilities: [Double]) {
        func label(_ text: Text, above block: NetworkLayout.Block, line: Int = 0, leading: Bool = false) {
            let y = max(block.origin.y - 32, 0) + CGFloat(line * 13)
            context.draw(text.font(.caption2).foregroundStyle(.secondary),
                         at: CGPoint(x: leading ? block.origin.x : block.origin.x + block.size.width / 2, y: y),
                         anchor: leading ? .topLeading : .top)
        }
        // input a0 as a grayscale image, min..max of this row
        if let block = layout.block(.input, layer: 0), input.count == block.count {
            let lo = input.min() ?? 0, hi = input.max() ?? 1, span = hi > lo ? hi - lo : 1
            for (i, v) in input.enumerated() {
                context.fill(Path(block.frame(i)), with: .color(Color(white: (v - lo) / span)))
            }
            label(Text(verbatim: "a0"), above: block)
            label(Text("input (\(block.count))"), above: block, line: 1)
        }
        for values in layers {
            let last = values.layer == sizes.count - 1
            if let block = layout.block(.z, layer: values.layer) {
                let limit = values.z.lazy.map(abs).max() ?? 0
                for (i, v) in values.z.enumerated() {
                    context.fill(Path(block.frame(i).insetBy(dx: 0.5, dy: 0.5)), with: .color(ColorScale.diverging(v, limit: limit)))
                }
                if last {
                    label(Text("z\(values.layer) logits"), above: block, leading: true)
                    label(Text("and softmax"), above: block, line: 1, leading: true)
                } else {
                    label(Text(verbatim: "z\(values.layer)"), above: block)
                    label(Text("L\(values.layer) (\(block.count))"), above: block, line: 1)
                }
                if last {
                    for i in 0..<block.count {
                        let frame = block.frame(i)
                        context.draw(Text(verbatim: "\(i)").font(.system(size: max(min(frame.height * 0.6, 12), 7)).monospacedDigit())
                                        .foregroundStyle(.white),
                                     at: CGPoint(x: frame.midX, y: frame.midY))
                    }
                }
            }
            if let a = values.a, let block = layout.block(.a, layer: values.layer) {
                let limit = a.max() ?? 0
                for (i, v) in a.enumerated() {
                    context.fill(Path(block.frame(i).insetBy(dx: 0.5, dy: 0.5)), with: .color(ColorScale.sequential(v, limit: limit)))
                }
                label(Text(verbatim: "a\(values.layer)"), above: block)
                label(Text("ReLU"), above: block, line: 1)
            }
        }
        if let block = layout.block(.probabilities, layer: sizes.count - 1), probabilities.count == block.count {
            let top = probabilities.indices.max { probabilities[$0] < probabilities[$1] }
            for (i, p) in probabilities.enumerated() {
                let frame = block.frame(i)
                let bar = CGRect(x: frame.minX, y: frame.minY + 1, width: max(1, 60 * p), height: frame.height - 2)
                context.fill(Path(bar), with: .color(i == top ? .accentColor : .secondary.opacity(0.5)))
            }
        }
        drawSelection(context: &context, layout: layout)
        if let highlight { drawHighlight(context: &context, layout: layout, highlight) }
    }

    /// The tensor a block shows; prediction and ranking are shown with the probabilities.
    static func tensorIds(of block: NetworkLayout.Block) -> Set<String> {
        switch block.kind {
        case .input: return ["a0"]
        case .z: return ["z\(block.layer)"]
        case .a: return ["a\(block.layer)"]
        case .probabilities: return ["probabilities", "prediction", "ranking"]
        }
    }

    func drawHighlight(context: inout GraphicsContext, layout: NetworkLayout,
                       _ highlight: (inputs: Set<String>, outputs: Set<String>)) {
        for block in layout.blocks {
            let ids = Self.tensorIds(of: block)
            let frame = CGRect(origin: block.origin, size: block.size).insetBy(dx: -3, dy: -3)
            if !ids.isDisjoint(with: highlight.outputs) {
                context.stroke(Path(roundedRect: frame, cornerRadius: 3), with: .color(.green), lineWidth: 2.5)
            } else if !ids.isDisjoint(with: highlight.inputs) {
                context.stroke(Path(roundedRect: frame, cornerRadius: 3), with: .color(.cyan),
                               style: StrokeStyle(lineWidth: 2, dash: [5, 3]))
            } else {
                context.fill(Path(frame), with: .color(Color(nsColor: .windowBackgroundColor).opacity(0.72)))
            }
        }
    }

    func drawSelection(context: inout GraphicsContext, layout: NetworkLayout) {
        guard let selection, let target = layout.block(.z, layer: selection.layer) else { return }
        let end = target.frame(selection.neuron)
        if let contributions, contributions.layer == selection.layer, contributions.neuron == selection.neuron {
            let source = selection.layer == 1 ? layout.block(.input, layer: 0)
                : (layout.block(.a, layer: selection.layer - 1) ?? layout.block(.z, layer: selection.layer - 1))
            if let source {
                let ranked = contributions.ranked().prefix(Self.shownConnections)
                let limit = ranked.first.map { abs(contributions.values[$0]) } ?? 0
                for i in ranked.reversed() where limit > 0 {
                    let v = contributions.values[i]
                    guard v != 0 else { continue }
                    let start = source.frame(i)
                    var path = Path()
                    path.move(to: CGPoint(x: start.midX, y: start.midY))
                    path.addLine(to: CGPoint(x: end.minX, y: end.midY))
                    let t = abs(v) / limit
                    context.stroke(path, with: .color((v < 0 ? Color.blue : Color.orange).opacity(0.35 + 0.6 * t)),
                                   lineWidth: 0.5 + 2.5 * t)
                    context.stroke(Path(start.insetBy(dx: -1, dy: -1)), with: .color(.white.opacity(0.8)), lineWidth: 1)
                }
            }
        }
        context.stroke(Path(end.insetBy(dx: -1.5, dy: -1.5)), with: .color(.white), lineWidth: 2)
        if let a = layout.block(.a, layer: selection.layer) {
            context.stroke(Path(a.frame(selection.neuron).insetBy(dx: -1.5, dy: -1.5)), with: .color(.white), lineWidth: 2)
        }
    }
}

/// The network mode of the detail view: the network canvas and the neuron inspector.
struct NetworkView: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace
    let row: Int

    var body: some View {
        @Bindable var model = model
        let sizes = trace.model["spec"]?["layer_sizes"]?.arrayValue?.compactMap { value -> Int? in value.intValue.map { Int($0) } } ?? []
        if sizes.count < 2 {
            ContentUnavailableView("This trace does not describe its layers", systemImage: "questionmark.circle")
        } else {
            let contributions = contributionsResult(sizes: sizes)
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Network").font(.title3.bold())
                    Text("Every cell is a value recorded in the trace (z before ReLU, a after). Colours are scaled per block: blue negative, orange positive, yellow for activations. Click a neuron to inspect it.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                NetworkCanvas(trace: trace, sizes: sizes, row: row, contributions: try? contributions?.get(),
                              selection: $model.selectedNeuron)
                    .frame(height: 300)
                Divider()
                if let selection = model.selectedNeuron, selection.layer < sizes.count,
                   selection.neuron < sizes[selection.layer] {
                    NeuronInspector(trace: trace, sizes: sizes, row: row, selection: selection,
                                    contributions: contributions)
                } else {
                    ContentUnavailableView("No neuron selected", systemImage: "hand.tap",
                                           description: Text("Click a cell of z or a to inspect that neuron."))
                        .frame(maxWidth: .infinity, minHeight: 160)
                }
            }
        }
    }

    func contributionsResult(sizes: [Int]) -> Result<Contributions, Error>? {
        guard let selection = model.selectedNeuron, let export = model.engine?.export else { return nil }
        return Result {
            try neuronContributions(trace: trace, modelId: export.modelId, layerSizes: export.layerSizes,
                                    params: export.params, layer: selection.layer, neuron: selection.neuron,
                                    sample: row)
        }
    }
}

struct NeuronInspector: View {
    @Environment(AppModel.self) private var model
    let trace: InferenceTrace
    let sizes: [Int]
    let row: Int
    let selection: NeuronRef
    let contributions: Result<Contributions, Error>?

    var body: some View {
        let layer = selection.layer, j = selection.neuron
        let last = layer == sizes.count - 1
        let z = value("z\(layer)", width: sizes[layer], index: j)
        let a = value("a\(layer)", width: sizes[layer], index: j)
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                Text(last ? "Output neuron \(j) (class \(j))" : "Layer \(layer) · neuron \(j)").font(.title3.bold())
                Spacer()
                Button("Clear selection", systemImage: "xmark.circle") { model.selectedNeuron = nil }
                    .buttonStyle(.borderless)
            }
            HStack(alignment: .top, spacing: 28) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 4) {
                    GridRow {
                        Text(verbatim: "z\(layer)[\(j)]").font(.callout.monospaced())
                        Text(verbatim: format(z)).font(.callout.monospacedDigit().bold())
                        Text("observed").font(.caption).foregroundStyle(.secondary)
                    }
                    if !last {
                        GridRow {
                            Text(verbatim: "a\(layer)[\(j)]").font(.callout.monospaced())
                            Text(verbatim: format(a)).font(.callout.monospacedDigit().bold())
                            Text(a == 0 ? "observed · inactive (ReLU cut z ≤ 0)" : "observed").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if case let .success(c)? = contributions {
                        GridRow {
                            Text(verbatim: "b\(layer)[\(j)]").font(.callout.monospaced())
                            Text(verbatim: format(c.bias)).font(.callout.monospacedDigit())
                            Text("parameter").font(.caption).foregroundStyle(.secondary)
                        }
                        GridRow {
                            Text(verbatim: "Σ c + b − z").font(.callout.monospaced())
                            Text(verbatim: c.residual.formatted(.number.notation(.scientific).precision(.significantDigits(2))))
                                .font(.callout.monospacedDigit())
                            Text(trace.backend["precision"]?.stringValue == "float16" ? "derived · float16 rounding on the device" : "derived · rounding only")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                if case let .success(c)? = contributions {
                    IncomingImages(contributions: c, weights: weights(), fanIn: sizes[layer - 1])
                }
            }
            switch contributions {
            case let .success(c)?:
                ContributionTable(contributions: c, inputs: inputRow(fanIn: sizes[layer - 1]),
                                  weights: weights(), inputName: "a\(layer - 1)")
            case let .failure(error)?:
                Label("Contributions are not available: \(String(describing: error))", systemImage: "info.circle")
                    .font(.caption).foregroundStyle(.secondary)
            case nil:
                Label("Contributions need the export of this trace's model.", systemImage: "info.circle")
                    .font(.caption).foregroundStyle(.secondary)
            }
            NeuronHistory(selection: selection, hasActivation: !last)
        }
    }

    func value(_ id: String, width: Int, index: Int) -> Double? {
        guard let all = trace.tensors[id]?.doubles(), row * width + index < all.count else { return nil }
        return all[row * width + index]
    }

    func inputRow(fanIn: Int) -> [Double] {
        guard let all = trace.tensors["a\(selection.layer - 1)"]?.doubles(), (row + 1) * fanIn <= all.count else { return [] }
        return Array(all[(row * fanIn)..<((row + 1) * fanIn)])
    }

    func weights() -> [Double] {
        guard let export = model.engine?.export, let w = export.params["W\(selection.layer)"] else { return [] }
        let width = export.layerSizes[selection.layer]
        return stride(from: selection.neuron, to: w.count, by: width).map { Double(w[$0]) }
    }

    func format(_ v: Double?) -> String {
        v.map { $0.formatted(.number.precision(.fractionLength(4))) } ?? "—"
    }
}

/// Incoming weights (parameters) and contributions (derived), as images when the
/// fan-in is a square (28×28 for the first layer), otherwise as a strip.
struct IncomingImages: View {
    let contributions: Contributions
    let weights: [Double]
    let fanIn: Int

    var body: some View {
        // The same grid as the network canvas, so positions match (28×28 for the input image).
        let (rows, columns) = NetworkLayout.grid(fanIn)
        HStack(alignment: .top, spacing: 16) {
            panel(title: Text("Incoming weights"), note: Text("parameter W\(contributions.layer)[:, \(contributions.neuron)]"),
                  values: weights, rows: rows, columns: columns)
            panel(title: Text("Contributions"), note: Text("derived: a\(contributions.layer - 1) · W"),
                  values: contributions.values, rows: rows, columns: columns)
        }
    }

    func panel(title: Text, note: Text, values: [Double], rows: Int, columns: Int) -> some View {
        VStack(spacing: 4) {
            DivergingImage(values: values, rows: rows, columns: columns)
                .frame(width: 140 * CGFloat(columns) / CGFloat(max(rows, columns)),
                       height: 140 * CGFloat(rows) / CGFloat(max(rows, columns)))
                .clipShape(RoundedRectangle(cornerRadius: 3))
                .overlay(RoundedRectangle(cornerRadius: 3).stroke(.separator))
            title.font(.caption.bold())
            note.font(.caption2).foregroundStyle(.secondary)
        }
    }
}

/// The largest contributions to the neuron's pre-activation, labelled as derived.
struct ContributionTable: View {
    let contributions: Contributions
    let inputs: [Double]
    let weights: [Double]
    let inputName: String
    static let rows = 8

    var body: some View {
        let ranked = contributions.ranked()
        let side = Int(Double(contributions.values.count).squareRoot())
        let square = contributions.layer == 1 && side * side == contributions.values.count && side > 4
        let positive = contributions.values.filter { $0 > 0 }.reduce(0, +)
        let negative = contributions.values.filter { $0 < 0 }.reduce(0, +)
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text("Largest contributions").font(.headline)
                Text("derived").font(.caption.bold()).padding(.horizontal, 6).padding(.vertical, 1)
                    .background(.purple.opacity(0.25), in: Capsule())
                Spacer()
                Text("Σ positive \(positive.formatted(.number.precision(.fractionLength(3)))) · Σ negative \(negative.formatted(.number.precision(.fractionLength(3))))")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 3) {
                GridRow {
                    Text("Input").gridColumnAlignment(.leading)
                    Text(verbatim: inputName)
                    Text("Weight")
                    Text("Contribution")
                }
                .font(.caption.bold()).foregroundStyle(.secondary)
                ForEach(ranked.prefix(Self.rows), id: \.self) { i in
                    GridRow {
                        Text(verbatim: square ? "\(i)  (r\(i / side), c\(i % side))" : "\(i)").gridColumnAlignment(.leading)
                        Text(verbatim: inputs[safe: i].map { $0.formatted(.number.precision(.fractionLength(4))) } ?? "—")
                        Text(verbatim: weights[safe: i].map { $0.formatted(.number.precision(.fractionLength(4))) } ?? "—")
                        Text(verbatim: contributions.values[i].formatted(.number.precision(.fractionLength(4))))
                            .foregroundStyle(contributions.values[i] < 0 ? .blue : .orange)
                    }
                    .font(.callout.monospacedDigit())
                }
            }
            Text("contribution[i] = \(inputName)[i] · W\(contributions.layer)[i, \(contributions.neuron)]; their sum plus the bias reproduces z up to rounding.")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }
}

/// The neuron's recorded values over the most recent inferences of this session.
struct NeuronHistory: View {
    @Environment(AppModel.self) private var model
    let selection: NeuronRef
    let hasActivation: Bool
    static let limit = 40

    struct Point: Identifiable {
        let index: Int
        let series: String
        let value: Double
        var id: String { "\(series)\(index)" }
    }

    var body: some View {
        let points = history()
        VStack(alignment: .leading, spacing: 6) {
            Text("Last \(points.count / (hasActivation ? 2 : 1)) inferences").font(.headline)
            if points.isEmpty {
                Text("No inferences yet in this session.").font(.caption).foregroundStyle(.secondary)
            } else {
                Chart(points) { point in
                    LineMark(x: .value("Inference", point.index), y: .value("Value", point.value))
                        .foregroundStyle(by: .value("Series", point.series))
                    PointMark(x: .value("Inference", point.index), y: .value("Value", point.value))
                        .foregroundStyle(by: .value("Series", point.series))
                        .symbolSize(14)
                }
                .chartXAxisLabel { Text("oldest → newest") }
                .frame(height: 140)
                Text("Values recorded in the traces of this session (first sample of each trace, same model).")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    func history() -> [Point] {
        guard let modelId = model.engine?.export.modelId else { return [] }
        let traces = model.recent.prefix(Self.limit).reversed().filter { $0.model["model_id"]?.stringValue == modelId }
        var points: [Point] = []
        for (k, trace) in traces.enumerated() {
            if let z = trace.tensors["z\(selection.layer)"]?.doubles(), selection.neuron < z.count {
                points.append(Point(index: k, series: "z", value: z[selection.neuron]))
            }
            if hasActivation, let a = trace.tensors["a\(selection.layer)"]?.doubles(), selection.neuron < a.count {
                points.append(Point(index: k, series: "a", value: a[selection.neuron]))
            }
        }
        return points
    }
}
