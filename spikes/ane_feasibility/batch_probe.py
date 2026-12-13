"""Phase 2C spike: does the planned device change with batch size? (MLComputePlan only.)

    python spikes/ane_feasibility/batch_probe.py OUT_DIR
"""

import sys
from pathlib import Path

import coremltools as ct
from export import convert, make_params
from plan import describe


def main(out: Path) -> None:
    params = make_params()
    for layout in ("linear", "conv"):
        for batch in (1, 8, 64, 512):
            path = out / f"probe_{layout}_b{batch}.mlpackage"
            convert(params, layout, "predict", "fp16", batch).save(str(path))
            compiled = ct.utils.compile_model(str(path))
            ops = describe(str(compiled), ct.ComputeUnit.CPU_AND_NE)["main"]
            print(f"{layout:6s} batch {batch:4d}: " + " ".join(
                f"{o['op'].split('.')[-1]}:{o['preferred']}" for o in ops))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
