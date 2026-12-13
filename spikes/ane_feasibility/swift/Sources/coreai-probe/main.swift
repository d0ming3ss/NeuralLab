// coreai-probe: load a model with CoreAI (macOS 27) preferring the Neural Engine, run a function.
//
//   coreai-probe MODEL.mlpackage FUNCTION BATCH neuralEngine|cpu SECONDS
import CoreAI
import Foundation

let args = CommandLine.arguments
guard args.count == 6, let batch = Int(args[3]), let seconds = Double(args[5]) else {
    FileHandle.standardError.write(Data("usage: coreai-probe MODEL FUNCTION BATCH neuralEngine|cpu SECONDS\n".utf8))
    exit(2)
}
let options: SpecializationOptions = args[4] == "cpu" ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
print("available compute unit kinds: \(ComputeUnitKind.availableKinds), architecture: \(AIModel.deviceArchitectureName)")
print("options: preferred \(String(describing: options.preferredComputeUnitKind)), allowed \(options.allowedComputeUnitKinds)")

let clock = ContinuousClock()
let t0 = clock.now
let model = try await AIModel(contentsOf: URL(fileURLWithPath: args[1]), options: options)
print("loaded in \(clock.now - t0); functions: \(model.functionNames)")
guard let function = try model.loadFunction(named: args[2]) else {
    print("no function \(args[2])"); exit(1)
}
var state: UInt64 = 0x9E3779B97F4A7C15
let values: [Float] = (0..<(batch * 784)).map { _ in
    state = state &* 6364136223846793005 &+ 1442695040888963407
    return Float(state >> 40) / Float(1 << 24)
}
let start = clock.now
var count = 0
var latencies: [Double] = []
var names: [String] = []
while clock.now - start < .seconds(seconds) {
    let input = NDArray(scalars: values, shape: [batch, 784])
    let t = clock.now
    let outputs = try await function.run(inputs: ["x": input])
    latencies.append(Double((clock.now - t).components.attoseconds) / 1e12)
    if names.isEmpty { names = Array(outputs.names) }
    count += 1
}
latencies.sort()
print(String(format: "executed %d runs, median %.1f µs; outputs %@", count,
             latencies[latencies.count / 2], names.joined(separator: ",")))
