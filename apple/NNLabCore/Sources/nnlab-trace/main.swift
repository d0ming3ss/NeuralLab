// nnlab-trace: command-line access to NNLabCore.
//   nnlab-trace read <bundle>...    read each bundle strictly and check that re-encoding
//                                   reproduces trace.json and tensors.bin byte for byte
//   nnlab-trace run <export> <images.u8> <height> <width> <out> [labels.u8]
//                                   run N raw uint8 images through the export's Core ML
//                                   trace function (Neural Engine), in batches of the
//                                   export's batch size, writing one trace per batch
//   nnlab-trace bench <export> <seconds> [cpuAndNeuralEngine|cpuOnly]
//                                   call the trace function on full batches for the
//                                   given time (the workload nnlab.export.profile records)
//   nnlab-trace events <events.jsonl>...
//                                   read each log strictly (port of read_events); one
//                                   JSON line each: events read, or the failing line
//   nnlab-trace verify <export> <bundle>...
//                                   verify each trace against the export's parameters
//                                   (port of verify_trace); one canonical JSON line each
//   nnlab-trace step-verify <bundle>...
//                                   read each training-step trace strictly and verify it in
//                                   float64 (port of verify_step_trace); one canonical JSON
//                                   line each: {trace, error, passed, checks}
import Foundation
import NNLabCore

func fail(_ message: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data("nnlab-trace: \(message)\n".utf8))
    exit(code)
}

let args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first else {
    fail("usage: nnlab-trace read <bundle>... | run <export> <images.u8> <height> <width> <out> [labels.u8]", code: 2)
}
switch command {
case "read":
    for path in args.dropFirst() {
        let url = URL(fileURLWithPath: path)
        do {
            let trace = try TraceBundle.read(url)
            let (header, blob) = try TraceBundle.encode(trace)
            let onDiskHeader = try Data(contentsOf: url.appendingPathComponent(TraceBundle.traceFile))
            let onDiskBlob = try Data(contentsOf: url.appendingPathComponent(TraceBundle.tensorFile))
            let same = header == onDiskHeader && blob == onDiskBlob
            guard same else { fail("\(trace.traceId): re-encoding differs") }
            print("\(trace.traceId) ok  tensors=\(trace.tensors.count) stages=\(trace.stages.count) prediction=\(trace.predictedClass.map(String.init) ?? "-")")
        } catch {
            fail("\(url.lastPathComponent): \(error)")
        }
    }
case "run":
    guard args.count == 6 || args.count == 7, let height = Int(args[3]), let width = Int(args[4]) else {
        fail("usage: nnlab-trace run <export> <images.u8> <height> <width> <out> [labels.u8]", code: 2)
    }
    do {
        let export = try ModelExport.open(URL(fileURLWithPath: args[1]))
        let pixels = try Data(contentsOf: URL(fileURLWithPath: args[2]))
        let labels = args.count == 7 ? [UInt8](try Data(contentsOf: URL(fileURLWithPath: args[6]))) : nil
        let size = height * width
        guard pixels.count % size == 0, labels == nil || labels!.count * size == pixels.count else {
            fail("the image file does not hold whole \(height)x\(width) images", code: 2)
        }
        let total = pixels.count / size
        let engine = try await CoreMLEngine.load(export)
        print("model     \(export.modelId)")
        print("evidence  \(engine.evidence["level"]!.stringValue!): \(engine.evidence["detail"]!.stringValue!)")
        let out = URL(fileURLWithPath: args[5])
        var correct = 0, modelNs: [Int64] = []
        let started = DispatchTime.now().uptimeNanoseconds
        for start in stride(from: 0, to: total, by: export.batch) {
            let count = min(export.batch, total - start)
            let images = try InputArray.images([UInt8](pixels[start * size..<(start + count) * size]),
                                               count: count, height: height, width: width)
            let trace = try engine.run(images, source: ["kind": .string("array")])
            try TraceBundle.write(trace, to: out)
            modelNs.append(trace.timing["model_pass_ns"]!.intValue.map(Int64.init)!)
            if let labels {
                let predicted = trace.tensors["prediction"]!.doubles().map { Int($0) }
                correct += zip(predicted, labels[start..<start + count]).filter { $0 == Int($1) }.count
            }
        }
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        modelNs.sort()
        print("traces    \(modelNs.count) for \(total) samples in \(String(format: "%.2f", elapsed)) s")
        print("model     median \(modelNs[modelNs.count / 2] / 1000) µs per batch call")
        if labels != nil { print("accuracy  \(String(format: "%.4f", Double(correct) / Double(total))) (\(correct)/\(total))") }
    } catch {
        fail("\(error)")
    }
case "bench":
    guard args.count == 3 || args.count == 4, let seconds = Double(args[2]),
          let units = ComputeUnits(rawValue: args.count == 4 ? args[3] : "cpuAndNeuralEngine")
    else { fail("usage: nnlab-trace bench <export> <seconds> [cpuAndNeuralEngine|cpuOnly]", code: 2) }
    do {
        let export = try ModelExport.open(URL(fileURLWithPath: args[1]))
        let engine = try await CoreMLEngine.load(export, units: units)
        var generator = SystemRandomNumberGenerator()
        let rows = (0..<export.batch * export.layerSizes[0]).map { _ in Float.random(in: -1...3, using: &generator) }
        let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(seconds * 1e9)
        var calls = 0, durations: [Int64] = []
        while DispatchTime.now().uptimeNanoseconds < deadline {
            durations.append(try engine.runModel(rows, count: export.batch).durationNs)
            calls += 1
        }
        durations.sort()
        print("{\"calls\":\(calls),\"median_ns\":\(durations[durations.count / 2]),\"units\":\"\(units.rawValue)\",\"evidence\":\"\(engine.evidence["level"]!.stringValue!)\"}")
    } catch {
        fail("\(error)")
    }
case "events":
    guard args.count >= 2 else { fail("usage: nnlab-trace events <events.jsonl>...", code: 2) }
    for path in args.dropFirst() {
        var result: [String: JSONValue] = ["events": .null, "error_line": .null, "error": .null]
        do {
            let events = try readEvents(Data(contentsOf: URL(fileURLWithPath: path)))
            result["events"] = .int(Int64(events.count))
        } catch let error as EventError {
            result["error_line"] = error.line.map { .int(Int64($0)) } ?? .null
            result["error"] = .string(error.message)
        } catch {
            fail("\(error)")
        }
        print(try CanonicalJSON.encodeString(.object(result)))
    }
case "verify":
    guard args.count >= 3 else { fail("usage: nnlab-trace verify <export> <bundle>...", code: 2) }
    do {
        let export = try ModelExport.open(URL(fileURLWithPath: args[1]))
        var allPassed = true
        for path in args.dropFirst(2) {
            let trace = try TraceBundle.read(URL(fileURLWithPath: path))
            let checks = try verifyTrace(trace, modelId: export.modelId, layerSizes: export.layerSizes,
                                         params: export.params)
            let ran = checks.compactMap(\.passed)
            let passed = !ran.isEmpty && ran.allSatisfy { $0 }
            allPassed = allPassed && passed
            print(try CanonicalJSON.encodeString(.object(["trace": .string(trace.traceId), "passed": .bool(passed),
                                                       "checks": .array(checks.map(\.json))])))
        }
        if !allPassed { exit(3) }
    } catch {
        fail("\(error)")
    }
case "step-verify":
    guard args.count >= 2 else { fail("usage: nnlab-trace step-verify <bundle>...", code: 2) }
    var allPassed = true
    for path in args.dropFirst() {
        var result: [String: JSONValue] = ["trace": .null, "error": .null, "passed": .bool(false), "checks": .array([])]
        do {
            let trace = try StepTraceBundle.read(URL(fileURLWithPath: path))
            let checks = verifyStepTrace(trace)
            let ran = checks.compactMap(\.passed)
            let passed = !ran.isEmpty && ran.allSatisfy { $0 }
            result["trace"] = .string(trace.traceId)
            result["passed"] = .bool(passed)
            result["checks"] = .array(checks.map(\.json))
        } catch let error as StepTraceError {
            result["error"] = .string(error.description)
        } catch {
            fail("\(error)")
        }
        allPassed = allPassed && result["passed"] == .bool(true)
        print(try CanonicalJSON.encodeString(.object(result)))
    }
    if !allPassed { exit(3) }
default:
    fail("unknown command \(command)", code: 2)
}
