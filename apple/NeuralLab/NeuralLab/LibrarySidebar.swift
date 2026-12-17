import NNLabCore
import SwiftUI

struct LibrarySidebar: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        List(selection: $model.sidebarSelection) {
            if model.runs.isEmpty, model.runsRoot != nil {
                Text("No training runs in this folder.")
                    .foregroundStyle(.secondary)
            }
            ForEach(model.runs) { run in
                Section {
                    RunHeader(run: run)
                    Label("Training history", systemImage: "chart.xyaxis.line")
                        .tag(AppModel.SidebarItem.training(run))
                    Label {
                        HStack {
                            Text("Learning")
                            Spacer()
                            Text(verbatim: "\(run.stepTraces.count)")
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                    } icon: { Image(systemName: "brain") }
                    .tag(AppModel.SidebarItem.learning(run))
                    if run.exports.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Not exported yet:").font(.caption).foregroundStyle(.secondary)
                            Text(verbatim: "python -m nnlab.export \(run.directory.lastPathComponent)")
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                        }
                        .selectionDisabled()
                    }
                    ForEach(run.exports) { export in
                        ExportRow(export: export).tag(AppModel.SidebarItem.export(export))
                    }
                } header: {
                    Text(verbatim: run.name)
                }
            }
        }
        .listStyle(.sidebar)
        .safeAreaInset(edge: .bottom) {
            HStack {
                Image(systemName: "folder")
                Text(verbatim: model.runsRoot?.path(percentEncoded: false) ?? "—")
                    .lineLimit(1).truncationMode(.head)
                    .font(.caption)
                Spacer()
                Button { model.rescan() } label: { Image(systemName: "arrow.clockwise") }
                    .buttonStyle(.borderless)
                    .help(Text("Reload Library"))
                Button { model.chooseRunsFolder() } label: { Image(systemName: "folder.badge.gearshape") }
                    .buttonStyle(.borderless)
                    .help(Text("Choose Runs Folder…"))
            }
            .padding(8)
            .background(.bar)
        }
    }
}

struct RunHeader: View {
    let run: RunSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(verbatim: run.architecture).font(.headline.monospacedDigit())
                Text(verbatim: run.dataKind.uppercased())
                    .font(.caption2.bold())
                    .padding(.horizontal, 5).padding(.vertical, 1)
                    .background(.quaternary, in: Capsule())
                Spacer()
                Text(LocalizedStringKey(run.status.capitalized)).font(.caption).foregroundStyle(.secondary)
            }
            Group {
                if let best = run.bestEpoch {
                    Text("Best epoch \(best) of \(run.epochsCompleted)")
                }
                if let value = run.bestValue {
                    Text(verbatim: "\(run.monitor) \(value.formatted(.number.precision(.fractionLength(4))))")
                }
                if let accuracy = run.testAccuracy {
                    Text("Test accuracy \(accuracy.formatted(.percent.precision(.fractionLength(2))))")
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .selectionDisabled()
        .padding(.vertical, 2)
    }
}

struct ExportRow: View {
    let export: ExportSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Image(systemName: "cpu")
                Text("Export \(String(export.exportId.prefix(8)))").font(.body.monospacedDigit())
                Spacer()
                ExportEvidenceBadge(export: export)
            }
            let parity = export.parityCounts
            Text("Parity: \(parity.samples) val · \(parity.failures) failures · \(parity.agree) agree")
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
            if !export.hasSamples {
                Text("No validation samples: python -m nnlab.export.samples")
                    .font(.caption2).foregroundStyle(.orange)
            }
        }
        .padding(.vertical, 2)
    }
}
