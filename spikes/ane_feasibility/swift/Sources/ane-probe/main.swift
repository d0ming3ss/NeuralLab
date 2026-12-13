// ane-probe: load a Core ML model natively, print MLComputePlan placement, run predictions.
//
//   ane-probe MODEL.mlpackage FUNCTION BATCH UNITS SECONDS [OUT.json]
//   UNITS: cpuAndNeuralEngine | cpuOnly | all
//
// With OUT.json, the outputs of one prediction on a fixed input are written for parity checks.
import CoreML
import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

func deviceName(_ device: MLComputeDevice) -> String {
    switch device {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "ANE"
    @unknown default: return "?"
    }
}

let args = CommandLine.arguments
guard args.count >= 6 else { fail("usage: ane-probe MODEL FUNCTION BATCH UNITS SECONDS [OUT.json]") }
let package = URL(fileURLWithPath: args[1])
let function = args[2]
guard let batch = Int(args[3]), batch > 0 else { fail("BATCH must be a positive integer") }
let units: MLComputeUnits
switch args[4] {
case "cpuAndNeuralEngine": units = .cpuAndNeuralEngine
case "cpuOnly": units = .cpuOnly
case "all": units = .all
default: fail("unknown UNITS \(args[4])")
}
guard let seconds = Double(args[5]) else { fail("SECONDS must be a number") }

let compiled = try MLModel.compileModel(at: package)
let config = MLModelConfiguration()
config.computeUnits = units
config.functionName = function

// 1. Planned placement (before execution).
let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
if case let .program(program) = plan.modelStructure, let fn = program.functions[function] {
    var line: [String] = []
    for op in fn.block.operations {
        guard let usage = plan.deviceUsage(for: op) else { continue }
        let name = op.operatorName.split(separator: ".").last.map(String.init) ?? op.operatorName
        line.append("\(name):\(deviceName(usage.preferred))")
    }
    print("plan \(function) \(args[4]): " + line.joined(separator: " "))
} else {
    print("plan: no ML program function \(function)")
}

// 2. Execution.
let model = try MLModel(contentsOf: compiled, configuration: config)
let input = try MLMultiArray(shape: [NSNumber(value: batch), 784], dataType: .float32)
var state: UInt64 = 0x9E3779B97F4A7C15
for i in 0..<(batch * 784) {  // deterministic pixel-like values in [0, 1)
    state = state &* 6364136223846793005 &+ 1442695040888963407
    input[i] = NSNumber(value: Float(state >> 40) / Float(1 << 24))
}
let features = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: input)])
var first = try model.prediction(from: features)
let clock = ContinuousClock()
let start = clock.now
var count = 0
var latencies: [Double] = []
while clock.now - start < .seconds(seconds) {
    let t0 = clock.now
    first = try model.prediction(from: features)
    latencies.append(Double((clock.now - t0).components.attoseconds) / 1e12)
    count += 1
}
latencies.sort()
let median = latencies.isEmpty ? 0 : latencies[latencies.count / 2]
print(String(format: "executed %d predictions, median %.1f µs", count, median))

// 3. Outputs of one prediction for parity (row-major float32).
if args.count > 6 {
    var outputs: [String: [Float]] = [:]
    var shapes: [String: [Int]] = [:]
    for name in first.featureNames {
        guard let array = first.featureValue(for: name)?.multiArrayValue else { continue }
        var values: [Float] = []
        values.reserveCapacity(array.count)
        for i in 0..<array.count { values.append(array[i].floatValue) }
        outputs[name] = values
        shapes[name] = array.shape.map { $0.intValue }
    }
    var inputValues: [Float] = []
    for i in 0..<input.count { inputValues.append(input[i].floatValue) }
    let json: [String: Any] = ["input": inputValues, "outputs": outputs, "shapes": shapes,
                               "units": args[4], "function": function, "batch": batch]
    let data = try JSONSerialization.data(withJSONObject: json)
    try data.write(to: URL(fileURLWithPath: args[6]))
}
