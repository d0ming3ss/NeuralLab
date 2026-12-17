import SwiftUI

@main
struct NeuralLabApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup("Neural Network Lab") {
            ContentView()
                .environment(model)
                .frame(minWidth: 1100, minHeight: 680)
                .task { model.runAutomationIfRequested() }
        }
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Choose Runs Folder…") { model.chooseRunsFolder() }
                    .keyboardShortcut("o", modifiers: [.command, .shift])
                Button("Open Trace Bundle…") { model.openTraceBundle() }
                    .keyboardShortcut("o")
                Divider()
                Button("Reload Library") { model.rescan() }
                    .keyboardShortcut("r")
            }
        }
    }
}

struct ContentView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        NavigationSplitView {
            LibrarySidebar()
                .navigationSplitViewColumnWidth(min: 260, ideal: 300)
        } detail: {
            DetailView()
        }
        .alert(model.message ?? "", isPresented: Binding(get: { model.message != nil },
                                                          set: { if !$0 { model.dismissMessage() } })) {
            Button("OK") { model.dismissMessage() }
        }
    }
}

struct DetailView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let run = model.learningRun {
            LearningView(run: run)
        } else if let run = model.trainingRun {
            TrainingLabView(run: run)
        } else {
            engineView
        }
    }

    @ViewBuilder var engineView: some View {
        switch model.engineState {
        case .none:
            if model.runsRoot == nil {
                ContentUnavailableView {
                    Label("No runs folder", systemImage: "folder.badge.questionmark")
                } description: {
                    Text("Choose the folder that holds the training runs, usually experiments/runs in the repository.")
                } actions: {
                    Button("Choose Runs Folder…") { model.chooseRunsFolder() }
                }
            } else {
                ContentUnavailableView {
                    Label("No model export", systemImage: "shippingbox")
                } description: {
                    Text("Export a trained run for the app first:")
                    Text(verbatim: "PYTHONPATH=src python -m nnlab.export experiments/runs/<run_id>")
                        .font(.system(.body, design: .monospaced))
                        .textSelection(.enabled)
                }
            }
        case let .loading(summary):
            ProgressView {
                Text("Loading the model on the Neural Engine…")
                Text(verbatim: summary.exportId).font(.caption).foregroundStyle(.secondary)
            }
        case let .failed(_, error):
            ContentUnavailableView {
                Label("The export could not be loaded", systemImage: "exclamationmark.triangle")
            } description: {
                Text(verbatim: error).textSelection(.enabled)
            }
        case .ready:
            InferenceLabView()
        }
    }
}
