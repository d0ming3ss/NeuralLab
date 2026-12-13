"""Instruments check that an export's model runs on the Neural Engine (D25, "profiled").

    python -m nnlab.export.profile EXPORT_DIR NNLAB_TRACE_BINARY [--seconds S]

Records `nnlab-trace bench` (the Swift engine calling the package's "trace" function on
full batches) with xctrace, or with --app the app itself in its automation mode
(`-automationExport EXPORT -automationBench SECONDS`: validation samples classified
through the same code path as the user interface), in three recordings:

1. Neural Engine + Core ML instruments, compute units cpuAndNeuralEngine: the Neural
   Engine must load a program of this model (an `ane-hw-intervals` row naming it);
2. Time Profiler, cpuAndNeuralEngine: CPU samples inside prediction are classified by
   the frameworks on their stack. Samples in the ANE client must be present and samples
   in CPU compute kernels (BNNS, BLAS, Espresso CPU) must be absent;
3. Time Profiler, cpuOnly (control): CPU compute kernel samples must be present, which
   shows the classifier sees CPU execution when it happens.

The result is written to EXPORT_DIR/profile.json, or the file named by --output
(canonical JSON; an existing record is replaced only with --replace). The Swift engine
reads profile.json. It names the package
digest, model_id, macOS version and machine model; the Swift engine reports
"profiled" only when all of them match where it runs. Exit 0 profiled, 1 not
profiled, 2 usage or tool error.
"""

import argparse
import collections
import datetime
import json
import platform
import re
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from nnlab.export.manifest import canonical

PROFILE_FILE = "profile.json"
PROFILE_FORMAT = "nnlab-ane-profile"

CATEGORIES = {  # first match wins
    "ane_client": ("_ANEClient", "_ANEProgramForEvaluation", "AneInferenceOperation",
                   "ANERequestReceiver", "ANEServices", "H11ANE"),
    "cpu_kernels": ("BNNS", "bnns", "cblas", "sgemm", "hgemm", "vDSP", "Espresso::BNNS",
                    "CPUBackend", "Espresso::generic", "E5RT::Ops::Impl::Cpu"),
}


class ProfileError(RuntimeError):
    pass


def _xctrace(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["xcrun", "xctrace", *args], **kwargs)


def workload(binary: Path, export: Path, seconds: float, units: str, app: bool) -> list[str]:
    """The recorded command: `nnlab-trace bench`, or the app's automation mode, which
    classifies validation samples through the same path as its user interface."""
    if app:
        return [str(binary), "-automationExport", str(export), "-automationBench", str(seconds),
                "-automationUnits", units]
    return [str(binary), "bench", str(export), str(seconds), units]


def _processes(binary: Path) -> set[int]:
    """Process ids whose command starts with `binary`."""
    listing = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True,
                             check=True).stdout
    found = set()
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        if command.startswith(str(binary)):
            found.add(int(pid))
    return found


def _reap(binary: Path, before: set[int]) -> None:
    """xctrace can leave a launched app suspended after the recording ends; kill only the
    processes of `binary` that appeared during this recording."""
    for pid in _processes(binary) - before:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _record(out: Path, binary: Path, export: Path, seconds: float, units: str,
            instruments: list[str], app: bool = False) -> Path:
    trace = out / f"{units}-{'-'.join(i.replace(' ', '') for i in instruments)}.trace"
    flags = []
    for instrument in instruments:
        flags += ["--template", instrument] if instrument == "Time Profiler" else ["--instrument",
                                                                                  instrument]
    before = _processes(binary)
    try:
        run = _xctrace("record", *flags, "--output", str(trace), "--launch", "--",
                       *workload(binary, export, seconds, units, app), capture_output=True,
                       text=True)
    finally:
        _reap(binary, before)
    if run.returncode != 0 or not trace.exists():
        raise ProfileError(f"xctrace record failed: {run.stderr.strip() or run.stdout.strip()}")
    return trace


def _export_table(trace: Path, schema: str, dest: Path) -> Path | None:
    toc = _xctrace("export", "--input", str(trace), "--toc", capture_output=True, text=True,
                   check=True).stdout
    if f'schema="{schema}"' not in toc:
        return None
    with dest.open("wb") as f:
        _xctrace("export", "--input", str(trace), "--xpath",
                 f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]',
                 stdout=f, stderr=subprocess.DEVNULL, check=True)
    return dest


def ane_programs(path: Path | None) -> list[str]:
    """Labels of Neural Engine compile/load/inference intervals."""
    if path is None:
        return []
    labels = []
    for row in re.findall(r"<row>.*?</row>", path.read_text(), re.S):
        labels += [f for f in re.findall(r'fmt="([^"]*)"', row)
                   if any(k in f for k in ("Compile", "Load", "Inference"))]
    return labels


def stack_categories(path: Path | None, process_prefix: str) -> dict[str, int]:
    """Time Profiler samples of the process, by the frameworks on their stack."""
    counts: collections.Counter = collections.Counter()
    if path is None:
        return {}
    frame_names, stacks, procs, thread_proc = {}, {}, {}, {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "frame" and "id" in el.attrib:
            frame_names[el.attrib["id"]] = el.attrib.get("name", "")
        elif el.tag in ("backtrace", "tagged-backtrace") and "id" in el.attrib:
            stacks[el.attrib["id"]] = [frame_names.get(f.attrib.get("id") or f.attrib.get("ref"), "")
                                       for f in el.findall("frame")]
        elif el.tag == "process" and "id" in el.attrib:
            procs[el.attrib["id"]] = el.attrib.get("fmt", "")
        elif el.tag == "thread" and "id" in el.attrib:
            proc = el.find("process")
            if proc is not None:
                thread_proc[el.attrib["id"]] = procs.get(proc.attrib.get("id")
                                                         or proc.attrib.get("ref"), "")
        elif el.tag == "row":
            thread = el.find("thread")
            tid = (thread.attrib.get("id") or thread.attrib.get("ref")) if thread is not None else None
            if tid is not None and thread_proc.get(tid, "").startswith(process_prefix):
                bt = el.find("backtrace")
                if bt is None:
                    bt = el.find("tagged-backtrace")
                frames = stacks.get(bt.attrib.get("id") or bt.attrib.get("ref"), []) \
                    if bt is not None else []
                text = "\n".join(frames)
                category = "other"
                if "prediction" not in text.lower():
                    category = "outside_prediction"
                else:
                    for name, needles in CATEGORIES.items():
                        if any(n in text for n in needles):
                            category = name
                            break
                counts[category] += 1
            el.clear()
    return dict(sorted(counts.items()))


def machine_model() -> str:
    return subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True,
                          check=True).stdout.strip()


def profile(export: Path, binary: Path, seconds: float = 3.0, *, app: bool = False) -> dict[str, Any]:
    manifest = json.loads((export / "export.json").read_text())
    name = binary.name
    with tempfile.TemporaryDirectory(prefix="nnlab-profile-") as scratch:
        out = Path(scratch)
        ane_trace = _record(out, binary, export, seconds, "cpuAndNeuralEngine",
                            ["Neural Engine", "Core ML"], app)
        programs = ane_programs(_export_table(ane_trace, "ane-hw-intervals", out / "ane.xml"))
        tp_ane = stack_categories(_export_table(
            _record(out, binary, export, seconds, "cpuAndNeuralEngine", ["Time Profiler"], app),
            "time-profile", out / "tp_ane.xml"), name)
        tp_cpu = stack_categories(_export_table(
            _record(out, binary, export, seconds, "cpuOnly", ["Time Profiler"], app),
            "time-profile", out / "tp_cpu.xml"), name)
    loaded = [p for p in programs if "trace" in p]
    checks = {
        "ane_program_loaded": bool(loaded),
        "ane_client_samples": tp_ane.get("ane_client", 0) > 0,
        "no_cpu_kernel_samples": tp_ane.get("cpu_kernels", 0) == 0,
        "control_sees_cpu_kernels": tp_cpu.get("cpu_kernels", 0) > 0,
    }
    passed = all(checks.values())
    detail = (f"Neural Engine program {loaded[0]!r} loaded; prediction samples "
              f"{tp_ane.get('ane_client', 0)} in the ANE client, {tp_ane.get('cpu_kernels', 0)} "
              f"in CPU kernels (cpuOnly control: {tp_cpu.get('cpu_kernels', 0)})") if passed else \
        "failed checks: " + ", ".join(k for k, v in checks.items() if not v)
    return {
        "format": PROFILE_FORMAT, "version": 1,
        "created": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": manifest["model"]["model_id"],
        "package_sha256": manifest["coreml"]["package_sha256"],
        "macos": platform.mac_ver()[0], "machine": machine_model(),
        "function": "trace", "seconds": seconds, "process": name,
        "workload": "app automation (validation samples through the UI path)" if app
        else "nnlab-trace bench",
        "result": "profiled" if passed else "not_profiled", "detail": detail, "checks": checks,
        "ane_programs": sorted(set(programs)),
        "time_profile": {"cpuAndNeuralEngine": tp_ane, "cpuOnly": tp_cpu},
    }


def main(argv: list[str] | None = None, *, out=sys.stdout, err=sys.stderr) -> int:
    parser = argparse.ArgumentParser(prog="python -m nnlab.export.profile", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("binary", type=Path,
                        help="the nnlab-trace executable, or with --app the app's executable "
                             "(NeuralLab.app/Contents/MacOS/NeuralLab)")
    parser.add_argument("--app", action="store_true",
                        help="profile the app process in its automation mode (D30)")
    parser.add_argument("--output", default=PROFILE_FILE,
                        help=f"file name inside the export (default {PROFILE_FILE})")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--replace", action="store_true", help="replace an existing profile.json")
    args = parser.parse_args(argv)
    if "/" in args.output:
        print("error: --output is a file name inside the export", file=err)
        return 2
    target = args.export / args.output
    if target.exists() and not args.replace:
        print(f"error: {args.output} exists; pass --replace", file=err)
        return 2
    if shutil.which("xcrun") is None or not args.binary.is_file():
        print("error: xcrun and the nnlab-trace binary are required", file=err)
        return 2
    try:
        record = profile(args.export, args.binary.resolve(), args.seconds, app=args.app)
    except (ProfileError, subprocess.CalledProcessError, OSError, KeyError) as error:
        print(f"error: {error}", file=err)
        return 2
    target.write_bytes(canonical(record))
    print(json.dumps({k: record[k] for k in ("result", "detail", "checks", "time_profile")},
                     indent=1), file=out)
    return 0 if record["result"] == "profiled" else 1


if __name__ == "__main__":
    sys.exit(main())
