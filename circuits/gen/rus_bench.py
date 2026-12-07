#!/usr/bin/env python3
"""rus_bench.py — M5 benchmark: arbitrary-angle rotations by repeat-until-success (RUS) PBC.

Families (phase rotations p(theta) = diag(1, e^{i theta}); rz differs by a global phase):
  tfim      n-qubit transverse-field Ising Trotter steps, ZZ angle 0.3, X angle 0.47
            (generic angles -> capped ladders, cap 20);
  qft_rt    QFT followed by its inverse on a basis state (controlled phases pi/2^k ->
            dyadic angles -> ladders that end in a Clifford; output = input, deterministic);
  rot_layers  layers of h + p(random angle) on every qubit + a CNOT chain.

Run from the fork root after `make bench_magic`:
    quantum-venv/bin/python circuits/gen/rus_bench.py [--validate]
Writes circuits/rus/<family>/*.qasm and report/bench_rus/{rus_counts.csv,
rus_validation.csv, table_rus.tex, table_rus_validation.tex, rus_hist.pdf, table_merge.tex}.
"""
import csv
import math
import os
import random
import subprocess
import sys

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magic_bench as mb  # noqa: E402  (exact simulator)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.path.join(ROOT, "build", "bench_magic")
CIRC = os.path.join(ROOT, "circuits", "rus")
OUT = os.path.join(ROOT, "report", "bench_rus")
CAP = 20
SHOTS_COUNT, SHOTS_SV, SEED = 1000, 2000, 7
EPS = 1e-10                          # target precision for the Clifford+T comparison
T_PER_ROT = 3 * math.log2(1 / EPS)   # ~ 3 log2(1/eps) T gates per synthesized z-rotation
MAX_SV_MEAS = 10**9                  # [#2] compressed statevector: every instance is validated
                                     # (was 22 with the lazy register, capped at 24 qubits)
FAM_LABEL = {"tfim": "TFIM Trotter", "qft_rt": "QFT + QFT$^{-1}$", "rot_layers": "rotation layers"}


class Circ(mb.Circ):
    def p(self, q, theta):
        self.g("p", q, theta=theta)

    def g(self, op, *qs, theta=None):
        self.ops.append((op, qs) if theta is None else (op, qs, theta))

    def cp(self, phi, c, t):           # controlled phase diag(1,1,1,e^{i phi})
        self.p(c, phi / 2); self.cx(c, t); self.p(t, -phi / 2); self.cx(c, t); self.p(t, phi / 2)

    def qasm(self):
        out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.n}];", f"creg c[{self.n}];"]
        for o in self.ops:
            if o[0] == "p":
                out.append(f"p({o[2]!r}) q[{o[1][0]}];")
            else:
                out.append(f"{o[0]} " + ",".join(f"q[{x}]" for x in o[1]) + ";")
        out += [f"measure q[{i}] -> c[{i}];" for i in range(self.n)]
        return "\n".join(out) + "\n"


def tfim(n, steps):
    c = Circ(n, "rus")
    for _ in range(steps):
        for i in range(n - 1):
            c.cx(i, i + 1); c.p(i + 1, 0.3); c.cx(i, i + 1)
        for i in range(n):
            c.h(i); c.p(i, 0.47); c.h(i)
    return c


def qft_rt(n):
    c = Circ(n, "rus")
    for i in range(n):                  # input basis state 1011...
        if (0b1011011 >> i) & 1: c.x(i)
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n): c.cp(math.pi / 2 ** (k - j), k, j)
    for j in reversed(range(n)):
        for k in reversed(range(j + 1, n)): c.cp(-math.pi / 2 ** (k - j), k, j)
        c.h(j)
    return c


def rot_layers(n, layers, seed=11):
    rng = random.Random(seed * 100 + n * 10 + layers)
    c = Circ(n, "rus")
    for _ in range(layers):
        for i in range(n):
            c.h(i); c.p(i, rng.uniform(-math.pi, math.pi))
        for i in range(n - 1):
            c.cx(i, i + 1)
    return c


FAMILIES = {
    "tfim": [(3, 1), (3, 2), (4, 2), (6, 2), (8, 4)],
    "qft_rt": [(3,), (4,), (5,), (6,)],
    "rot_layers": [(3, 2), (4, 3), (6, 4)],
}
BUILDERS = {"tfim": tfim, "qft_rt": qft_rt, "rot_layers": rot_layers}


def name_of(fam, args):
    return fam + "_" + "_".join(map(str, args))


def exact_dist(c):
    n = c.n
    psi = np.zeros((2,) * n + (1,), complex); psi[(0,) * n] = 1
    for o in c.ops:
        if o[0] == "p":
            idx = [slice(None)] * (n + 1); idx[o[1][0]] = 1
            psi = psi.copy(); psi[tuple(idx)] *= np.exp(1j * o[2])
        else:
            psi = mb.apply(psi, n, o[0], o[1])
    p = np.abs(psi[..., 0]) ** 2
    return {"".join(map(str, b)): float(p[b]) for b in np.ndindex(*([2] * n)) if p[b] > 1e-12}


# [2026-12-02] ladder_len / expected_rungs (circuit model over the INPUT rotations) removed:
# the model is now computed by bench_magic over the compiled ladders (column model_rungs).


def main():
    os.makedirs(OUT, exist_ok=True)
    items = []
    for fam, sizes in FAMILIES.items():
        os.makedirs(os.path.join(CIRC, fam), exist_ok=True)
        for args in sizes:
            c = BUILDERS[fam](*args)
            path = os.path.join(CIRC, fam, name_of(fam, args) + ".qasm")
            with open(path, "w") as fh: fh.write(c.qasm())
            items.append((fam, args, c, path))
    out = subprocess.run([BIN, "counts", str(SHOTS_COUNT), str(SEED)] + [p for *_, p in items],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    data = {(r["name"], int(r["greedy"])): r for r in csv.DictReader(out.splitlines())}
    rows = []
    for fam, args, c, path in items:
        r = data[(name_of(fam, args), -1)]
        hist = {int(k): int(v) for k, v in (kv.split(":") for kv in r["meas_hist"].split(";"))}
        n_rot = int(r["n_rot"]); fixed = int(r["n_t"]) + 2 * int(r["n_cs"]) + 3 * int(r["n_ccz"])
        rungs = float(r["gadget_meas"]) - fixed
        rows.append(dict(
            family=fam, args="x".join(map(str, args)), qubits=int(r["qubits"]),
            n_rot=n_rot, n_t=int(r["n_t"]), rus_qubits=int(r["rus_qubits"]),
            # [2026-12-02] model over the COMPILED ladders (rotation merging is a circuit
            # optimization, available to a circuit-model compiler too); n_rot_input = input
            n_rot_input=int(r["n_rot_input"]),
            rungs_per_rot=rungs / n_rot, model_rungs_per_rot=float(r["model_rungs"]) / n_rot,
            measured=float(r["measured"]), meas_max=max(hist), gadget_meas=float(r["gadget_meas"]),
            rus_fail=int(r["rus_fail"]), avg_w=float(r["avg_w"]), max_w=int(r["max_w"]),
            synth_t=round(n_rot * T_PER_ROT) + int(r["n_t"]), hist=r["meas_hist"]))
    with open(os.path.join(OUT, "rus_counts.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"counts: {len(rows)} circuits")
    for r in rows:
        print(f"  {r['family']:10s} {r['args']:5s} rot={r['n_rot']:3d} T={r['n_t']:3d} reserved={r['rus_qubits']:4d} "
              f"rungs/rot={r['rungs_per_rot']:.3f} (model {r['model_rungs_per_rot']:.3f}) "
              f"meas={r['measured']:.2f} (max {r['meas_max']}) gadget={r['gadget_meas']:.2f} fail={r['rus_fail']}")

    lines = []
    for r in rows:
        lines.append(f"{FAM_LABEL[r['family']]} & {r['args'].replace('x', ', ')} & {r['qubits']} & "
                     f"{r['n_rot']} ({r['n_rot_input']}) & {r['n_t']} & {r['rus_qubits']} & {r['rungs_per_rot']:.2f} & "
                     f"{r['model_rungs_per_rot']:.2f} & {r['measured']:.1f} & {r['meas_max']} & "
                     f"{r['avg_w']:.1f}\\,/\\,{r['max_w']} & {r['synth_t']} \\\\")
    with open(os.path.join(OUT, "table_rus.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n\\bottomrule\n")
    hist_figure(rows)

    # [2026-12-02] before/after rotation merging: rus_counts_before_merging.csv holds the
    # counts of the optimizer without rotation merging (commit 343ef79, same seed/shots).
    before_path = os.path.join(OUT, "rus_counts_before_merging.csv")
    if os.path.exists(before_path):
        with open(before_path) as fh:
            before = {(b["family"], b["args"]): b for b in csv.DictReader(fh)}
        mlines = []
        for r in rows:
            b = before[(r["family"], r["args"])]
            mb, ma = int(b["n_t"]) + int(b["rus_qubits"]), r["n_t"] + r["rus_qubits"]
            gb, ga = float(b["gadget_meas"]), r["gadget_meas"]
            mlines.append(f"{FAM_LABEL[r['family']]} & {r['args'].replace('x', ', ')} & "
                          f"{b['n_rot']} & {r['n_rot']} & {b['n_t']} & {r['n_t']} & {mb} & {ma} & "
                          f"{gb:.1f} & {ga:.1f} & {100 * (gb - ga) / gb:.0f}\\,\\% \\\\")
        with open(os.path.join(OUT, "table_merge.tex"), "w") as fh:
            fh.write("\n".join(mlines) + "\n\\bottomrule\n")   # \input + \bottomrule in tabular fails

    if "--validate" in sys.argv:
        val = []
        for (fam, args, c, path), r in zip(items, rows):
            if r["meas_max"] > MAX_SV_MEAS: continue
            out = subprocess.run([BIN, "hist", str(SHOTS_SV), str(SEED), path], cwd=ROOT,
                                 capture_output=True, text=True, check=True)
            hist = {k: int(v) for k, v in (l.split() for l in out.stdout.splitlines())}
            ex = exact_dist(c)
            bad = sum(v for k, v in hist.items() if k not in ex)
            obs, exp, ro, re_ = [], [], 0, 0.0
            for k in sorted(ex, key=ex.get, reverse=True):
                e = ex[k] * SHOTS_SV
                if e >= 5: obs.append(hist.get(k, 0)); exp.append(e)
                else: ro += hist.get(k, 0); re_ += e
            if re_ > 0: obs.append(ro); exp.append(re_)
            obs, exp = np.array(obs, float), np.array(exp)
            stat = float(((obs - exp) ** 2 / exp).sum()); df = len(obs) - 1
            p = float(chi2.sf(stat, df)) if df > 0 else 1.0
            ok = bad == 0 and p > 1e-4
            live = int(out.stderr.split("sv_max_live")[1].split()[0])
            val.append(dict(family=fam, args=r["args"], q=c.n, n_rot=r["n_rot"], outcomes=len(ex),
                            chi2=round(stat, 2), df=df, p=p, impossible=bad, ok=ok, live=live,
                            sv_stats=out.stderr.strip()))
            print(f"  validate {name_of(fam, args):14s} outcomes={len(ex):3d} chi2={stat:7.1f} df={df:3d} "
                  f"p={p:.3g} impossible={bad} {'PASS' if ok else 'FAIL'} | {out.stderr.strip()}", flush=True)
        with open(os.path.join(OUT, "rus_validation.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(val[0])); w.writeheader(); w.writerows(val)
        with open(os.path.join(OUT, "table_rus_validation.tex"), "w") as fh:
            fh.write("\n".join(
                f"{FAM_LABEL[v['family']]} & {v['args'].replace('x', ', ')} & {v['q']} & {v['n_rot']} & "
                f"{v['live']} & {v['outcomes']} & "
                f"{v['chi2']:.1f} & {v['df']} & {v['p']:.2f} & {'pass' if v['ok'] else 'FAIL'} \\\\"
                for v in val) + "\n\\bottomrule\n")
        print(f"validation: {sum(v['ok'] for v in val)}/{len(val)} pass")


def hist_figure(rows, pick=("tfim", "6x2")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = next(x for x in rows if x["family"] == pick[0] and x["args"] == pick[1])
    h = {int(k): int(v) for k, v in (kv.split(":") for kv in r["hist"].split(";"))}
    ks = sorted(h)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.bar(ks, [h[k] / SHOTS_COUNT for k in ks], color="C0", width=0.8)
    ax.axvline(r["measured"], color="C3", ls="--", lw=1, label=f"mean {r['measured']:.1f}")
    ax.set_xlabel("quantum Pauli measurements per shot")
    ax.set_ylabel("fraction of shots")
    ax.set_title(f"TFIM, $n=6$, 2 steps: {r['n_rot']} rotations, "
                 f"{r['rus_qubits']} reserved ladder qubits", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "rus_hist.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
