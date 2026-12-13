// swift-tools-version: 6.0
// NNLabCore: reading and writing InferenceTrace v1 bundles and model exports, and the
// Core ML (Neural Engine) inference engine of the Neural Network Lab app (Phase 2F).
import PackageDescription

let package = Package(
    name: "NNLabCore",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "NNLabCore", targets: ["NNLabCore"]),
        .executable(name: "nnlab-trace", targets: ["nnlab-trace"]),
    ],
    targets: [
        .target(name: "NNLabCore"),
        .executableTarget(name: "nnlab-trace", dependencies: ["NNLabCore"]),
        .testTarget(name: "NNLabCoreTests", dependencies: ["NNLabCore"], exclude: ["Fixtures"]),
    ]
)
