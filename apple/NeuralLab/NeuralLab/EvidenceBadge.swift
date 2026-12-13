import NNLabCore
import SwiftUI

/// The device evidence of a trace, worded as D22 requires: "Runs on the Neural Engine"
/// only at `profiled`; lower levels say exactly what is known.
struct EvidenceBadge: View {
    let level: String
    let detail: String

    var body: some View {
        Label { Text(title) } icon: { Image(systemName: symbol) }
            .font(.callout.weight(.semibold))
            .padding(.horizontal, 10).padding(.vertical, 5)
            .foregroundStyle(color)
            .background(color.opacity(0.14), in: Capsule())
            .help(Text(verbatim: detail))
    }

    var title: LocalizedStringKey {
        switch level {
        case "profiled": "Runs on the Neural Engine (profiled)"
        case "planned": "Planned for the Neural Engine (not profiled)"
        case "requested": "Neural Engine requested (not confirmed)"
        case "none": "CPU only"
        default: "Unknown device evidence"
        }
    }

    var symbol: String {
        switch level {
        case "profiled": "checkmark.seal.fill"
        case "planned": "list.bullet.clipboard"
        case "requested": "questionmark.circle"
        default: "cpu"
        }
    }

    var color: Color {
        switch level {
        case "profiled": .green
        case "planned": .blue
        case "requested": .orange
        default: .secondary
        }
    }
}

/// The evidence an export will get on this Mac, before it is loaded.
struct ExportEvidenceBadge: View {
    let export: ExportSummary

    var body: some View {
        let (text, color): (LocalizedStringKey, Color) =
            if export.profileMatches && export.profileResult == "profiled" && export.plannedLevel == "planned" {
                ("profiled", .green)
            } else if export.plannedLevel == "planned" {
                ("planned", .blue)
            } else {
                (LocalizedStringKey(export.plannedLevel), .orange)
            }
        Text(text)
            .font(.caption2.bold())
            .padding(.horizontal, 6).padding(.vertical, 2)
            .foregroundStyle(color)
            .background(color.opacity(0.14), in: Capsule())
            .help(helpText)
    }

    var helpText: Text {
        if export.profileMatches { return Text("Instruments record matches this Mac and macOS version.") }
        if export.hasProfile { return Text("The Instruments record was made for another build, Mac or macOS version; run nnlab.export.profile again.") }
        return Text("No Instruments record; run python -m nnlab.export.profile to establish profiled evidence.")
    }
}
