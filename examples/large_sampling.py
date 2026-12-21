#!/usr/bin/env python3
"""Reproduce the five full-readout examples in the PBC-MinMem report."""
import argparse
import platform
import time
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "pbc"
SHOTS = 1000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(path, seed=7, timings=False):
    qasm = path.read_text()
    width = int(re.search(r"qreg q\[(\d+)\]", qasm)[1])
    t_count = len(re.findall(r"^t ", qasm, re.M))
    args = ["--task1", "./", path.stem, "--mbqc", "--reorder",
            "--shots", str(SHOTS), "--threads", "1", "--seed", str(seed)]
    histograms = []
    elapsed = []
    for extra in ([], ["--reference-backend"]):
        with tempfile.TemporaryDirectory(prefix="large-pbc-") as work:
            shutil.copy(path, work)
            start = time.perf_counter()
            output = subprocess.check_output([str(BINARY), *args, *extra],
                                             cwd=work, text=True, timeout=300)
            elapsed.append(time.perf_counter() - start)
        hist = re.findall(r"^  ([01]+) : (\d+)$", output, re.M)
        if any(len(x) != width for x, _ in hist) or sum(int(n) for _, n in hist) != SHOTS:
            raise ValueError(f"Invalid full-readout histogram for {path.name}")
        histograms.append(sorted(hist))
    if histograms[0] != histograms[1]:
        raise ValueError(f"CPU paths disagree on seeded counts for {path.name}")
    counters = json.loads(output.split("Reference backend: ")[1])
    if counters["sessions"] != SHOTS:
        raise ValueError(f"Unexpected session count for {path.name}")
    row = dict(input=path.name, sha256=digest(path), args=args, output_bits=width,
                t_gates=t_count, matched_shots=SHOTS, counters=counters)
    if timings:
        row["wall_s"] = dict(fused=elapsed[0], reference=elapsed[1])
    return row


if __name__ == "__main__":
    files = sorted((ROOT / "examples" / "large").glob("*.qasm"))
    if len(files) != 5:
        raise ValueError("Expected five report fixtures in examples/large")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", action="store_true",
                        help="time both CPU paths for seeds 7, 17 and 37")
    args = parser.parse_args()
    seeds = [7, 17, 37] if args.timings else [7]
    data = dict(binary_sha256=digest(BINARY),
                runs=[sample(f, seed, args.timings) for seed in seeds for f in files])
    if args.timings:
        data.update(platform=platform.platform(), python=platform.python_version())
    print(json.dumps(data, indent=2))
