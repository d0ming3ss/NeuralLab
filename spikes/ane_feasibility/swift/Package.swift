// swift-tools-version: 6.0
// Phase 2C spike: native Core ML / CoreAI probes (FEASIBILITY CODE, not product code).
import PackageDescription

let package = Package(
    name: "ane-probe",
    platforms: [.macOS("27.0")],
    targets: [
        .executableTarget(name: "ane-probe"),
        .executableTarget(name: "coreai-probe"),
    ]
)
