#!/usr/bin/env python3
"""run_adders.py — temporary-AND adder vs Cuccaro adder through the Task-1 CLI (2026-12-04).

Run from the fork root after `make` (needs build/pbc):
    quantum-venv/bin/python circuits/gen/run_adders.py [--validate]

The temporary-AND adder (magic_bench.and_adder; Gidney, arXiv:1709.06648) is written as a
unitary circuit whose AND qubits are not read out. Its uncompute Toffolis then pass the free
test, and --free-groups replaces each by a measurement of the AND qubit and a classically
controlled CZ (measurement-based uncomputation, report Sec. "free groups"): no change in the
compiler, the input language still has no mid-circuit measurement.

Counts (dummy mode, --mbqc, compressed register, one probe shot, seed 1): magic qubits
(= quantum measurements) and live magic register, for no flag / --free-groups / --two-sided,
both adders, forms ccz / rel / 7t, n = 2 ... 12. Circuits are built into build/adders/ (the CLI
writes MSI and output files next to the circuit), the table goes to report/bench/adders.csv.

--validate: n = 2, 3, 4, every form, --free-groups and --two-sided, string and MBQC pipelines,
statevector shots against the exact output law of the input (marginal on the read qubits,
chi-squared). Control: the same shots against the law of the circuit with its first
Toffoli/T line removed must be rejected wherever that law differs by TVD > 0.1.
"""
import csv
import os
import re
import subprocess
import sys

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magic_bench as mb  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PBC = os.path.join(ROOT, "build", "pbc")
WORK = os.path.join(ROOT, "build", "adders")
OUT = os.path.join(ROOT, "report", "bench", "adders.csv")
SIZES = [2, 3, 4, 6, 8, 10, 12]
FLAGS = {"none": [], "fg": ["--free-groups"], "two": ["--two-sided"]}
SHOTS_SV = 8000


def write(builder, fam, n, form):
    c = builder(n, form)
    name = f"{fam}_{n}_{form}"
    with open(os.path.join(WORK, name + ".qasm"), "w") as fh:
        fh.write(c.qasm())
    return name, c


def cli(name, flags, shots=1, seed=1, dummy=True, mbqc=True):
    cmd = ["perl", "-e", "alarm 900; exec @ARGV", PBC, "--task1", WORK + "/", name, "--shots", str(shots),
           "--seed", str(seed), "--sv-mode", "compressed"] + (["--dummy"] if dummy else ["--threads", "4"]) + \
          (["--mbqc"] if mbqc else []) + flags
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{name} {flags}: rc={r.returncode}\n{r.stdout[-400:]}{r.stderr[-400:]}")
    return r.stdout


def counts(out):
    magic = int(re.search(r"=== Compiled Circuit.*?\nQubits: (\d+)", out, re.S).group(1)) - 1
    live = re.search(r"Live magic register.*?: (\d+) qubits", out)
    return magic, int(live.group(1)) if live else 0


def histogram(out):
    h = out[out.find("Histogram:"):]
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+([01]+) : (\d+)$", h, re.M)}


def exact_law(c):
    """output law of circuit c on its read qubits (c.meas, in that order)"""
    psi = np.zeros((2,) * c.n + (1,), complex)
    psi[(0,) * c.n] = 1
    p = np.abs(mb.run(c, psi)[..., 0]) ** 2
    meas = list(range(c.n)) if c.meas is None else c.meas
    other = tuple(q for q in range(c.n) if q not in meas)
    pm = p.sum(axis=other) if other else p          # remaining axes: the read qubits, increasing
    order = sorted(meas)
    law = {}
    for idx in zip(*np.nonzero(pm > 1e-13)):
        bits = dict(zip(order, idx))
        key = "".join(str(bits[q]) for q in meas)
        law[key] = law.get(key, 0.0) + float(pm[idx])
    return law


def chi2_p(law, hist, shots):
    if any(law.get(o, 0) < 1e-12 for o in hist):
        return 0.0
    obs, exp, ro, re_ = [], [], 0, 0.0
    for o, p in law.items():
        e = p * shots
        if e >= 5:
            obs.append(hist.get(o, 0)); exp.append(e)
        else:
            ro += hist.get(o, 0); re_ += e
    if re_ > 0:
        obs.append(ro); exp.append(re_)
    obs, exp = np.array(obs, float), np.array(exp)
    df = len(obs) - 1
    return float(chi2.sf(((obs - exp) ** 2 / exp).sum(), df)) if df > 0 else 1.0


def run_counts():
    rows = []
    for fam, builder in (("and_adder", mb.and_adder), ("cuccaro", mb.cuccaro)):
        for n in SIZES:
            for form in mb.FORMS:
                name, c = write(builder, fam, n, form)
                row = dict(family=fam, n=n, form=form, qubits=c.n, read=len(c.meas) if c.meas else c.n)
                for key, fl in FLAGS.items():
                    row[f"magic_{key}"], row[f"live_{key}"] = counts(cli(name, fl))
                rows.append(row)
                print(f"  {name:18s} qubits {c.n:2d}  magic {row['magic_none']:3d} -> {row['magic_fg']:3d} (--free-groups)"
                      f"  live {row['live_none']:2d} / {row['live_fg']:2d} / {row['live_two']:2d}", flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nmagic qubits with --free-groups (and_adder / cuccaro):")
    for form in mb.FORMS:
        a = {r["n"]: r["magic_fg"] for r in rows if r["family"] == "and_adder" and r["form"] == form}
        b = {r["n"]: r["magic_fg"] for r in rows if r["family"] == "cuccaro" and r["form"] == form}
        print(f"  {form:3s}: " + "  ".join(f"n={n}: {a[n]}/{b[n]}" for n in SIZES))
    print(f"written {OUT}")


def run_validation():
    runs = bad = ctl = ctl_rej = 0
    worst = 1.0
    seed = 100000
    for n in (2, 3, 4):
        for form in mb.FORMS:
            name, c = write(mb.and_adder, "and_adder", n, form)
            law = exact_law(c)
            brk = mb.and_adder(n, form)                 # control: first Toffoli / T line removed
            k = next(i for i, (op, _) in enumerate(brk.ops) if op in ("ccx", "t", "tdg"))
            del brk.ops[k]
            blaw = exact_law(brk)
            tvd = 0.5 * sum(abs(law.get(o, 0) - blaw.get(o, 0)) for o in set(law) | set(blaw))
            for flag in ("--free-groups", "--two-sided"):
                for mbqc in (False, True):
                    seed += 1000
                    h = histogram(cli(name, [flag], shots=SHOTS_SV, seed=seed, dummy=False, mbqc=mbqc))
                    assert sum(h.values()) == SHOTS_SV
                    p, pb = chi2_p(law, h, SHOTS_SV), chi2_p(blaw, h, SHOTS_SV)
                    runs += 1; bad += p < 1e-4; worst = min(worst, p)
                    if tvd > 0.1:
                        ctl += 1; ctl_rej += pb < 1e-4
                    print(f"  {name:16s} {flag:14s} {'mbqc' if mbqc else 'str '} outcomes {len(law):4d}  p = {p:.3g}"
                          f"   control (TVD {tvd:.2f}): p = {pb:.2g}", flush=True)
    print(f"RUNS {runs}  p < 1e-4: {bad}  min p = {worst:.3g};  control (TVD > 0.1): rejected {ctl_rej}/{ctl}")
    return bad == 0


def main():
    os.makedirs(WORK, exist_ok=True)
    run_counts()
    if "--validate" in sys.argv and not run_validation():
        sys.exit(1)


if __name__ == "__main__":
    main()
