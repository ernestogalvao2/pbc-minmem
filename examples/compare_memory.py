#!/usr/bin/env python3
"""Reproduce the partial-readout and sampling-budget tables in the report."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "pbc"
COMMON = ["--seed", "7", "--threads", "1"]
FIVE = ROOT / "examples/five_t.qasm"
JOINT = ROOT / "examples/five_t_joint.qasm"
SIX = ROOT / "tests/cap/e2e_ising6x3.qasm"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(path, task, flags):
    args = [task, "./", path.stem, *flags, *COMMON]
    outputs = []
    for backend in ([], ["--reference-backend"]):
        with tempfile.TemporaryDirectory(prefix="pbc-memory-") as tmp:
            shutil.copy(path, tmp)
            proc = subprocess.run([str(EXE), *args, *backend], cwd=tmp, text=True,
                                  capture_output=True, check=True, timeout=120)
            if "WARNING:" in proc.stderr + proc.stdout:
                raise RuntimeError(proc.stderr + proc.stdout)
            outputs.append(proc.stdout)
    counters = json.loads(outputs[1].split("Reference backend: ")[1])
    return dict(input=str(path.relative_to(ROOT)), sha256=sha(path),
                args=args, counters=counters), outputs


def sample(path, mode, shots, flag):
    row, outputs = run(path, "--task1", ["--mbqc", flag, "--complete-readouts",
                                         mode, "--shots", str(shots)])
    counts = [dict((k, int(v)) for k, v in re.findall(r"^  ([01]+) : (\d+)$", s, re.M))
              for s in outputs]
    if (counts[0] != counts[1] or set(counts[0]) != {"0", "1"} or
            sum(counts[0].values()) != shots or row["counters"]["sessions"] != shots):
        raise ValueError((path, mode, counts))
    row["histogram"] = counts[0]
    return row


def estimate(path, cap, policy, *, report_model=False):
    flags = ["--cap", str(cap), "--precision", "0.05", "--confidence", "0.99"]
    if policy != "hoeffding":
        flags.append("--opt-sampling")
    if policy == "tree":
        flags.append("--adaptive")
    row, outputs = run(path, "--task2", flags)

    def metrics(s):
        def num(key, cast=int):
            return cast(re.search(re.escape(key) + r" (\S+)", s)[1].rstrip(";"))
        return dict(samples=num("Samples:"), estimate=num("Estimated probability:", float),
                    circuits=num("Sample circuits compiled:"), live=num("largest live register (all shots)"),
                    selected="tree" if "-> adaptive tree:" in s else "fixed",
                    norm=num("Tree L1 norm (Z):" if "Tree L1 norm" in s else "L1 norm:", float))
    row.update(metrics(outputs[0]))
    if metrics(outputs[0]) != metrics(outputs[1]) or max(row["live"], row["counters"]["peak_live"]) > cap:
        raise ValueError((path, cap, policy, outputs))
    if report_model:
        peaks = [int(re.search(r"worst register: (\d+)", out)[1]) for out in outputs]
        if peaks[0] != peaks[1] or peaks[0] > cap:
            raise ValueError((path, cap, peaks))
        row["modeled_peak"] = peaks[0]
    return row


if __name__ == "__main__":
    rows = [sample(FIVE, m, 4096, "--two-sided") for m in ("off", "z", "xyz")]
    rows.append(sample(JOINT, "z", 4096, "--two-sided"))
    rows.extend(sample(SIX, m, 256, "--reorder") for m in ("off", "z", "xyz"))
    rows.extend(estimate(SIX, c, p) for c, p in [(3, "fixed"), (2, "hoeffding"),
                                                (2, "fixed"), (2, "tree"), (1, "tree")])
    rows.append(estimate(FIVE, 0, "tree"))
    print(json.dumps(dict(schema=1, binary_sha256=sha(EXE), runs=rows), indent=2))
