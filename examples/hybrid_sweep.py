#!/usr/bin/env python3
"""Run a fixed-accuracy hybrid comparison. Each invocation uses fresh scratch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "cap"
CASES = {"e2e_ising6x3":2, "e2e_ising8":1, "e2e_heis8":4, "e2e_tfim2d_3x3":1}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(exe, wd, case, cap, seed, adaptive, reference):
    args = ["--task2", "./", case, "--cap", str(cap), "--precision", "0.05",
            "--confidence", "0.99", "--threads", "1", "--seed", str(seed), "--opt-sampling"]
    if adaptive:
        args.append("--adaptive")
    if reference:
        args.append("--reference-backend")
    start = time.perf_counter()
    result = subprocess.run([str(exe)] + args, cwd=wd, text=True, capture_output=True, timeout=300)
    elapsed = time.perf_counter() - start
    if result.returncode or "WARNING:" in result.stdout:
        raise RuntimeError(f"{args}\n{result.stderr}\n{result.stdout}")
    def field(pattern, convert=int):
        hit = re.search(pattern, result.stdout)
        if hit is None:
            raise ValueError("Unexpected CLI output\n" + result.stdout)
        return convert(hit[1])
    row = dict(args=args, wall_s=elapsed, estimate=field(r"Estimated probability: (\S+)",float),
               samples=field(r"Samples: (\d+)"), circuits=field(r"Sample circuits compiled: (\d+)"),
               live=field(r"largest live register \(all shots\) (\d+)"),
               selected="tree" if "-> adaptive tree:" in result.stdout else "fixed",
               worst=field(r"worst register: (\d+)"))
    if max(row["live"],row["worst"]) > cap:
        raise RuntimeError("cap exceeded")
    if reference:
        row["counters"] = field(r"Reference backend: (.+)",json.loads)
        if row["counters"]["peak_live"] > cap:
            raise RuntimeError("adapter exceeded cap")
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="new JSON file, never overwritten")
    parser.add_argument("--case",choices=CASES,action="append",help="default all four cases")
    parser.add_argument("--seeds", type=int,nargs="+",default=[7])
    parser.add_argument("--binary",type=Path,default=ROOT/"build"/"pbc")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("choose a fresh --out path")
    if not all(0 < x < 2**31 for x in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("supply distinct positive 31-bit seeds")
    exe = args.binary.resolve(strict=True)
    truth = {k:float(v) for k,v in (l.split() for l in (FIX/"e2e_fixtures.txt").read_text().splitlines() if l.strip())}
    rows = []
    data = dict(schema=1, binary_sha256=sha(exe), platform=platform.system(),
                arch=platform.machine(), python=platform.python_version(), inputs={}, runs=rows)
    with tempfile.TemporaryDirectory(prefix="pbc-") as td:
        wd = Path(td)
        for case in args.case or CASES:
            src = FIX/(case+".qasm")
            data["inputs"][case] = dict(sha256=sha(src), probability=truth[case])
            shutil.copyfile(src, wd/src.name)
            for seed in args.seeds:
                for cap in (CASES[case],CASES[case]+1):
                    for tree in (False,True):
                        native,ref = [run(exe,wd,case,cap,seed,tree,r) for r in (False,True)]
                        for key in ("estimate","samples","circuits","live","selected","worst"):
                            if native[key] != ref[key]:
                                raise RuntimeError(f"seeded comparison differs in {key}: {native} vs {ref}")
                        rows.append(dict(case=case,cap=cap,seed=seed,adaptive_requested=tree,
                                         absolute_error=abs(ref["estimate"]-truth[case]),
                                         native=native,reference=ref))
                        print(case, seed, cap, "adaptive" if tree else "static", ref["selected"],
                              ref["samples"], ref["circuits"], ref["counters"]["read_release"], flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")

if __name__ == "__main__":
    main()
