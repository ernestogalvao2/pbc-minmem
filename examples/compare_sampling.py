#!/usr/bin/env python3
"""Check seeded Task 1 histograms with two implementations of measurement."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import tempfile
import hashlib

repo = Path(__file__).resolve().parents[1]
binary = repo/"build"/"pbc"
inputs = ["examples/interference.qasm", "tests/cap/e2e_ising6x3.qasm",
          "tests/cap/e2e_heis8.qasm", "circuits/bench/cuccaro/cuccaro_2_ccz.qasm"]
rows = []
with tempfile.TemporaryDirectory(prefix="sampling-") as td:
    for name in inputs:
        f = repo/name
        shutil.copyfile(f, Path(td)/f.name)
        for flag in ("", "--free-groups", "--two-sided", "--reorder"):
            args = ["--task1","./",f.stem,"--mbqc","--shots","256","--seed","7","--threads","1"]
            if flag:
                args.append(flag)
            hist = []
            for extra in ([],["--reference-backend"]):
                result = subprocess.run([str(binary)]+args+extra, text=True, cwd=td,
                                        capture_output=True,timeout=60,check=True)
                matches = re.findall(r"^  ([01]+) : (\d+)$",result.stdout, re.M)
                hist.append({x:int(n) for x,n in matches})
            if hist[0] != hist[1] or sum(hist[1].values()) != 256:
                raise RuntimeError((name,flag,hist))
            stats = json.loads(result.stdout.split("Reference backend: ")[1])
            if stats["sessions"] != 256:
                raise RuntimeError("probe or missing session")
            rows.append(dict(input=name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                             args=args,histogram=hist[0],counters=stats))
print(json.dumps(dict(schema=1,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                      runs=rows),indent=2))
