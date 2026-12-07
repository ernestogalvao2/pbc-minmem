#!/usr/bin/env python3
"""run_bench.py — M4 benchmark of PBC_cpp_magic on the circuits of magic_bench.py.

Run from the fork root after `make bench_magic`:
    quantum-venv/bin/python circuits/gen/run_bench.py [--validate]

Writes to report/bench/:
  counts.csv       per (circuit, form, greedy): raw gate counts, magic qubits after the
                   T-count optimizer, measured Paulis, mean/max magic weight (dummy mode)
  validation.csv   chi-squared of PBC statevector histograms vs exact distribution
                   (--validate; instances with <= MAX_SV_MAGIC magic qubits)
  table_*.tex      LaTeX tables for report/magic_gadgets.tex
  overhead.pdf     hybrid sample overhead vs physical magic-qubit budget
Cost model: T-equivalents = n_T + c * n_CCZ (c = CCZ/T factory-cost ratio, default 2).
Hybrid overhead for a budget M: minimal prod l1^2 over virtualized gadgets that leave
<= M physical magic qubits (same exact rule as `--max-magic`).
"""
import csv
import math
import os
import subprocess
import sys

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magic_bench as mb  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.path.join(ROOT, "build", "bench_magic")
OUT = os.path.join(ROOT, "report", "bench")
SHOTS_COUNT, SHOTS_SV, SEED = 500, 4000, 7
MAX_SV_MAGIC = 10**9   # [#2] compressed statevector: every instance (was 16 with the eager register)
C_DEFAULT = 2.0
L1SQ = {"t": 2.0, "cs": (11 / 5) ** 2, "ccz": (23 / 9) ** 2}
FORM_LABEL = {"ccz": "CCZ", "rel": "4T-rel", "7t": "7T"}
FAM_LABEL = {"cascade": "Toffoli cascade", "mcx_clean": "MCX, clean aux.",
             "mcx_dirty": "MCX, borrowed aux.", "cuccaro": "Cuccaro adder", "grover": "Grover"}


def raw_counts(path):
    n_t = n_ccx = n_ccz = 0
    for line in open(path):
        op = line.split(" ")[0]
        n_t += op in ("t", "tdg"); n_ccx += op == "ccx"; n_ccz += op == "ccz"
    return n_t, n_ccx + n_ccz


def min_overhead(n_t, n_cs, n_ccz, budget):
    """Minimal prod l1^2 leaving <= budget physical magic qubits (None if impossible)."""
    need = n_t + 2 * n_cs + 3 * n_ccz - budget
    if need <= 0:
        return 1.0
    best = None
    for c3 in range(n_ccz + 1):
        for c2 in range(n_cs + 1):
            c1 = max(0, need - 3 * c3 - 2 * c2)
            if c1 > n_t:
                continue
            v = L1SQ["t"] ** c1 * L1SQ["cs"] ** c2 * L1SQ["ccz"] ** c3
            best = v if best is None else min(best, v)
    return best


def circuits():
    for fam, (builder, sizes) in mb.FAMILIES.items():
        for size in sizes:
            for form in mb.FORMS:
                path = os.path.join(ROOT, "circuits", "bench", fam, f"{fam}_{size}_{form}.qasm")
                if os.path.exists(path):
                    yield fam, size, form, path


def run_counts():
    rows = []
    items = list(circuits())
    out = subprocess.run([BIN, "counts", str(SHOTS_COUNT), str(SEED)] + [p for *_, p in items],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    data = {}
    for r in csv.DictReader(out.splitlines()):
        data[(r["name"], int(r["greedy"]))] = r
    for fam, size, form, path in items:
        name = os.path.basename(path)[:-5]
        raw_t, raw_tof = raw_counts(path)
        for g in (-1, 1):
            r = data[(name, g)]
            rows.append(dict(family=fam, size=size, form=form, greedy=g, qubits=int(r["qubits"]),
                             raw_t=raw_t, raw_tof=raw_tof, magic=int(r["magic"]), n_t=int(r["n_t"]),
                             n_cs=int(r["n_cs"]), n_ccz=int(r["n_ccz"]),
                             measured=float(r["measured"]), avg_w=float(r["avg_w"]),
                             max_w=int(r["max_w"]), depth=float(r["depth"]), cx=float(r["cx"])))
    return rows


def run_validation(rows):
    res = []
    for r in rows:
        if r["greedy"] != -1 or r["magic"] > MAX_SV_MAGIC:
            continue
        fam, size, form = r["family"], r["size"], r["form"]
        path = os.path.join(ROOT, "circuits", "bench", fam, f"{fam}_{size}_{form}.qasm")
        run = subprocess.run([BIN, "hist", str(SHOTS_SV), str(SEED), path], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        out = run.stdout
        hist = {k: int(v) for k, v in (l.split() for l in out.splitlines())}
        st = run.stderr.split()                       # "measured X magic Y avg_w Z ... sv_max_live L"
        sv = {st[i]: st[i + 1] for i in range(0, len(st) - 1, 2)}
        exact = mb.distribution(mb.FAMILIES[fam][0](size, form))
        bad = sum(v for k, v in hist.items() if k not in exact)
        keys = sorted(exact, key=exact.get, reverse=True)
        obs, exp, ro, re_ = [], [], 0, 0.0          # merge bins with expected < 5
        for k in keys:
            e = exact[k] * SHOTS_SV
            if e >= 5: obs.append(hist.get(k, 0)); exp.append(e)
            else: ro += hist.get(k, 0); re_ += e
        if re_ > 0: obs.append(ro); exp.append(re_)
        obs, exp = np.array(obs, float), np.array(exp)
        stat = float(((obs - exp) ** 2 / exp).sum()); df = len(obs) - 1
        p = float(chi2.sf(stat, df)) if df > 0 else 1.0
        ok = bad == 0 and p > 1e-4
        res.append(dict(family=fam, size=size, form=form, q=r["qubits"], magic=r["magic"],
                        live=int(sv["sv_max_live"]), outcomes=len(exact),
                        chi2=round(stat, 2), df=df, p=p, impossible=bad, ok=ok,
                        sv_measured=float(sv["measured"]), sv_avg_w=float(sv["avg_w"]),
                        dummy_avg_w=r["avg_w"]))
        print(f"  {fam}_{size}_{form:4s} q={r['qubits']:2d} magic={r['magic']:3d} live={sv['sv_max_live']:>2s} "
              f"chi2={stat:7.1f} df={df:3d} p={p:.3g} impossible={bad} {'PASS' if ok else 'FAIL'}",
              flush=True)
    return res


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def sci(v):
    if v < 1000:
        return f"{v:.3g}"
    e = int(math.floor(math.log10(v)))
    return f"${v / 10 ** e:.1f}\\times10^{{{e}}}$"


def tex_tables(rows):
    by = {(r["family"], r["size"], r["form"], r["greedy"]): r for r in rows}
    lines = []
    for fam, (_, sizes) in mb.FAMILIES.items():
        for size in sizes:
            forms = [f for f in mb.FORMS if (fam, size, f, -1) in by]
            ref = by[(fam, size, "ccz", -1)]
            best_t = min(by[(fam, size, f, -1)]["n_t"] for f in forms if f != "ccz")
            cstar = (best_t - ref["n_t"]) / ref["n_ccz"] if ref["n_ccz"] else float("nan")
            for i, f in enumerate(forms):
                r0, r1 = by[(fam, size, f, -1)], by[(fam, size, f, 1)]
                cost = r0["n_t"] + C_DEFAULT * r0["n_ccz"]
                ov = min_overhead(r0["n_t"], r0["n_cs"], r0["n_ccz"], ref["magic"])
                head = (f"{FAM_LABEL[fam]} & {size} & {r0['qubits']} & {r0['raw_tof']}"
                        if i == 0 else " & & &")
                lines.append(
                    f"{head} & {FORM_LABEL[f]} & {r0['raw_t']} & {r0['n_t']} & {r0['n_ccz']} & "
                    f"\\textbf{{{r0['magic']}}} & {r0['measured']:.0f} & "
                    f"{r0['avg_w']:.2f}\\,/\\,{r0['max_w']} & {r1['avg_w']:.2f}\\,/\\,{r1['max_w']} & "
                    f"{cost:g} & {sci(ov)} & " + (f"{cstar:.2f}" if i == 0 else "") + r" \\")
            lines.append(r"\addlinespace")
    with open(os.path.join(OUT, "table_counts.tex"), "w") as fh:
        fh.write("\n".join(lines[:-1]) + "\n\\bottomrule\n")   # rule inside: \input + rule breaks


def tex_validation(res):
    lines = [f"{FAM_LABEL[v['family']]} & {v['size']} & {FORM_LABEL[v['form']]} & {v['q']} & "
             f"{v['magic']} & {v['live']} & "
             f"{v['outcomes']} & {v['chi2']:.1f} & {v['df']} & {v['p']:.2f} & "
             f"{'pass' if v['ok'] else 'FAIL'} \\\\" for v in res]
    with open(os.path.join(OUT, "table_validation.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n\\bottomrule\n")


def overhead_figure(rows, fam="cuccaro", size=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {(r["form"]): r for r in rows if r["family"] == fam and r["size"] == size and r["greedy"] == -1}
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    style = {"ccz": ("C0", "-", "o"), "rel": ("C1", "--", "s"), "7t": ("C3", ":", "^")}
    for f in mb.FORMS:
        if f not in by: continue
        r = by[f]
        ms = list(range(0, r["magic"] + 1))
        ov = [min_overhead(r["n_t"], r["n_cs"], r["n_ccz"], m) for m in ms]
        col, ls, mk = style[f]
        ax.step(ms, ov, where="post", color=col, ls=ls, label=f"{FORM_LABEL[f]} ({r['magic']} magic qubits)")
        ax.plot([r["magic"]], [1], marker=mk, color=col, ms=4)
    ax.set_yscale("log"); ax.set_xlabel("physical magic-qubit budget $M$")
    ax.set_ylabel(r"sample overhead $\prod \ell_1^2$")
    ax.set_title(f"{FAM_LABEL[fam]}, $n={size}$", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "overhead.pdf")); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = run_counts()
    write_csv(os.path.join(OUT, "counts.csv"), rows)
    tex_tables(rows)
    overhead_figure(rows)
    assert all(abs(r["measured"] - r["magic"]) < 1e-9 for r in rows), "measured != magic somewhere"
    print(f"counts: {len(rows)} rows; measured Paulis == magic qubits in all of them")
    if "--validate" in sys.argv:
        res = run_validation(rows)
        write_csv(os.path.join(OUT, "validation.csv"), res)
        tex_validation(res)
        print(f"validation: {sum(v['ok'] for v in res)}/{len(res)} pass")
        same = all(abs(v["sv_measured"] - v["magic"]) < 1e-9 for v in res)
        dw = max(abs(v["sv_avg_w"] - v["dummy_avg_w"]) / v["dummy_avg_w"] for v in res)
        print(f"statevector: measured Paulis == magic qubits in every run: {same}; "
              f"largest relative difference of average weight vs dummy: {dw:.3%}; "
              f"largest live register - q: {max(v['live'] - v['q'] for v in res):+d}")


if __name__ == "__main__":
    main()
