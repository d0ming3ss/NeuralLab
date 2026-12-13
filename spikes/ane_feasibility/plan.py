"""Phase 2C spike: Core ML's per-operation device plan (MLComputePlan) for each variant.

FEASIBILITY CODE. MLComputePlan is Core ML's estimate made *before* execution
(evidence level "planned"), not proof of where operations ran.

    python spikes/ane_feasibility/plan.py OUT_DIR   (after export.py)
"""

import json
import sys
from pathlib import Path

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan


def device_name(device) -> str:
    name = type(device).__name__
    return {"MLCPUComputeDevice": "CPU", "MLGPUComputeDevice": "GPU",
            "MLNeuralEngineComputeDevice": "ANE"}.get(name, name)


def describe(compiled: str, units: ct.ComputeUnit) -> dict:
    plan = MLComputePlan.load_from_path(path=compiled, compute_units=units)
    program = plan.model_structure.program
    result = {}
    for function_name, function in program.functions.items():
        ops = []
        for op in function.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            if usage is None:
                continue  # constants have no device
            ops.append({
                "op": op.operator_name,
                "outputs": [o.name for o in op.outputs],
                "preferred": device_name(usage.preferred_compute_device),
                "supported": sorted(device_name(d) for d in usage.supported_compute_devices),
                "cost": None if cost is None else round(cost.weight, 4),
            })
        result[function_name] = ops
    return result


def main(out: Path) -> None:
    report = {}
    for package in sorted(out.glob("*.mlpackage")):
        compiled = ct.utils.compile_model(str(package))
        report[package.stem] = {units.name: describe(str(compiled), units)
                                for units in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.ALL)}
        for units, functions in report[package.stem].items():
            for function, ops in functions.items():
                devices = " ".join(f"{o['op']}:{o['preferred']}" for o in ops)
                print(f"{package.stem:12s} {units:10s} {function:8s} {devices}")
    (out / "compute_plan.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
