"""Phase 2C spike: record the native probe with Instruments and count Neural Engine evidence.

FEASIBILITY CODE. Records `ane-probe` with the "Neural Engine" and "Core ML"
instruments (xctrace), then reads from the trace:
- ane-hw-intervals: Neural Engine compile / program-load intervals (by model name);
- kdebug events of class 0x85 emitted by the probe process itself (per
  subclass/code), so that a Neural-Engine run can be compared with a CPU-only run
  of the same model: events whose count tracks the number of predictions in the
  ANE run and is absent in the CPU run are per-request Neural Engine traffic.

    python spikes/ane_feasibility/profile.py OUT_DIR NAME PACKAGE FUNCTION BATCH UNITS SECONDS
"""

import collections
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROBE = Path(__file__).resolve().parent / "swift" / ".build" / "release" / "ane-probe"


def export(trace: Path, xpath: str, dest: Path) -> Path:
    with dest.open("wb") as f:
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath],
                       stdout=f, stderr=subprocess.DEVNULL, check=True)
    return dest


def table_indexes(trace: Path) -> dict:
    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                         capture_output=True, text=True, check=True).stdout
    tables = re.findall(r"<table ([^>]*)/>", toc)
    return {i: attrs for i, attrs in enumerate(tables, start=1)}


def ane_intervals(path: Path) -> list:
    rows = re.findall(r"<row>.*?</row>", path.read_text(), re.S)
    out = []
    for r in rows:
        fmts = re.findall(r'fmt="([^"]*)"', r)
        label = next((f for f in fmts if "Compile" in f or "Load" in f or "Inference" in f), fmts[2:5])
        out.append({"start": fmts[0], "duration": fmts[1], "label": label})
    return out


def kdebug_counts(path: Path, process_prefix: str = "") -> collections.Counter:
    """Count (process, subclass, code, func) of class-0x85 events; with a prefix, only
    from processes whose name starts with it."""
    by_id = {}       # id -> fmt (for refs)
    thread_proc = {}  # thread id -> process fmt
    counts = collections.Counter()
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "process" and "id" in el.attrib:
            by_id[el.attrib["id"]] = el.attrib.get("fmt", "")
        elif el.tag == "thread" and "id" in el.attrib:
            proc = el.find("process")
            if proc is not None:
                thread_proc[el.attrib["id"]] = by_id.get(proc.attrib.get("id") or proc.attrib.get("ref"), "")
        elif el.tag.startswith("kdebug-") and "id" in el.attrib:
            by_id[el.attrib["id"]] = el.attrib.get("fmt", "")
        elif el.tag == "row":
            thread = el.find("thread")
            tid = thread.attrib.get("id") or thread.attrib.get("ref") if thread is not None else None
            if tid is not None and thread_proc.get(tid, "").startswith(process_prefix):
                fields = {}
                for tag in ("kdebug-class", "kdebug-subclass", "kdebug-code", "kdebug-func"):
                    child = el.find(tag)
                    if child is not None:
                        fields[tag] = child.attrib.get("fmt") or by_id.get(child.attrib.get("ref"), "")
                if "0x85" in fields.get("kdebug-class", ""):
                    process = re.sub(r" \(\d+\)$", "", thread_proc.get(tid, ""))
                    counts[(process, fields.get("kdebug-subclass"), fields.get("kdebug-code"),
                            fields.get("kdebug-func"))] += 1
            el.clear()
    return counts


def main(out, name, package, function, batch, units, seconds):
    out = Path(out)
    trace = out / f"profile_{name}.trace"
    shutil.rmtree(trace, ignore_errors=True)
    run = subprocess.run(["xcrun", "xctrace", "record", "--instrument", "Neural Engine",
                          "--instrument", "Core ML", "--output", str(trace), "--launch", "--",
                          str(PROBE), package, function, batch, units, seconds],
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(run.stdout + run.stderr)
    # the probe's own count of predictions, from a run outside Instruments for reference
    tables = table_indexes(trace)
    report = {"name": name, "units": units, "batch": int(batch)}
    for i, attrs in tables.items():
        xpath = f'/trace-toc/run[@number="1"]/data/table[{i}]'
        if 'schema="ane-hw-intervals"' in attrs:
            report["ane_hw_intervals"] = ane_intervals(export(trace, xpath, out / f"{name}_ane.xml"))
        elif 'schema="kdebug"' in attrs and "0x85" in attrs:
            path = export(trace, xpath, out / f"{name}_kdebug{i}.xml")
            counts = kdebug_counts(path)
            path.unlink()
            report[f"kdebug_table_{i}"] = {" | ".join(k): v for k, v in counts.most_common(40)}
    (out / f"profile_{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:8])


# --- CPU-side call stacks (Time Profiler) -------------------------------------------

CATEGORIES = {  # first match wins, checked from the innermost frame outwards
    "ane_request": ("_ANEClient", "_ANEProgramForEvaluation", "AneInferenceOperation",
                    "ANERequestReceiver", "ANEServices", "H11ANE"),
    "cpu_kernels": ("BNNS", "bnns", "cblas", "sgemm", "hgemm", "vDSP", "Espresso::BNNS",
                    "CPUBackend", "Espresso::generic", "E5RT::Ops::Impl::Cpu"),
}


def stack_summary(path: Path, process_prefix: str = "ane-probe") -> dict:
    """Classify every Time Profiler sample of the probe by the frameworks on its stack."""
    frame_names, stacks = {}, {}
    thread_proc, procs = {}, {}
    counts = collections.Counter()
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
                thread_proc[el.attrib["id"]] = procs.get(proc.attrib.get("id") or proc.attrib.get("ref"), "")
        elif el.tag == "row":
            thread = el.find("thread")
            tid = (thread.attrib.get("id") or thread.attrib.get("ref")) if thread is not None else None
            if tid is None or not thread_proc.get(tid, "").startswith(process_prefix):
                el.clear()
                continue
            bt = el.find("tagged-backtrace") if el.find("backtrace") is None else el.find("backtrace")
            frames = stacks.get(bt.attrib.get("id") or bt.attrib.get("ref"), []) if bt is not None else []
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
    return dict(counts)


def time_profile(out, name, package, function, batch, units, seconds):
    out = Path(out)
    trace = out / f"tp_{name}.trace"
    shutil.rmtree(trace, ignore_errors=True)
    subprocess.run(["xcrun", "xctrace", "record", "--template", "Time Profiler", "--output",
                    str(trace), "--launch", "--", str(PROBE), package, function, batch, units, seconds],
                   capture_output=True, check=True)
    xml = export(trace, '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]',
                 out / f"tp_{name}.xml")
    return stack_summary(xml)
