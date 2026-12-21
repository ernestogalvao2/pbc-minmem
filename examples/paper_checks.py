#!/usr/bin/env python3
"""Reproduce both papers' small examples. Python 3.9+, standard library only."""
from collections import defaultdict
import cmath
import hashlib
import json
import math
import platform
import re
import sys
from compare_memory import ROOT, EXE, run, estimate, sha

PAPER = ROOT / "examples/paper"
SHOTS = 8192


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def evolve(path):
    """Direct statevector evaluation of the fixtures, independent of PBC."""
    lines = path.read_text().splitlines()
    n = int(re.fullmatch(r"qreg q\[(\d+)\];", lines[2])[1])
    require(1 <= n <= 4, path)
    state = [1] + [0] * ((1 << n) - 1)
    outputs = []
    for line in lines[4:]:
        gate = line.split()[0]
        masks = [1 << int(x) for x in re.findall(r'q\[(\d+)\]', line)]
        a = masks[0]
        if gate == "measure":
            outputs.append(a)
            continue
        require(not outputs, line)
        if gate == "h":
            for i in range(len(state)):
                if not i & a:
                    x, y = state[i], state[i | a]
                    state[i], state[i | a] = (x+y)/math.sqrt(2), (x-y)/math.sqrt(2)
        elif gate == "cx":
            b = masks[1]
            for i in range(len(state)):
                if i & a and not i & b:
                    state[i], state[i | b] = state[i | b], state[i]
        else:
            angle = {"t": 1, "tdg": -1, "cs": 2, "ccz": 4}[gate]
            for i in range(len(state)):
                if all(i & m for m in masks):
                    state[i] *= cmath.exp(1j * angle * math.pi/4)
    dist = defaultdict(float)
    for i, amp in enumerate(state):
        dist["".join("1" if i & m else "0" for m in outputs)] += abs(amp)**2
    require(abs(sum(dist.values()) - 1) < 1e-12, path)
    return state, dict(dist)


def chain(path, early):
    """Read the X and ZZ rotations, then enumerate the two spaces at each cut."""
    text = path.read_text().splitlines()
    require(text[-8:] == [f"h q[{j}];" for j in range(4)] +
            [f"measure q[{j}] -> c[{j}];" for j in range(4)], path)
    lines = text[4:-8]
    axes = []
    for i in range(0, len(lines), 3):
        left, t, right = lines[i:i+3]
        require(left == right and t.startswith('t '), lines)
        target = re.fullmatch(r"t q\[([0-3])\];", t)
        require(target, t)
        j = int(target[1])
        if left == f"h q[{j}];":
            axes.append((1 << j, 0))
        else:
            require(left == f"cx q[{j-1}],q[{j}];", left)
            axes.append((0, 3 << (j-1)))
    require(len(axes) == 7, axes)
    def commute(x, z):
        return bin(x & z).count('1') % 2 == 0
    profile = []
    for k in range(8):
        past_z = [z for z in range(16) if all(commute(x, z) for x, _ in axes[:k])]
        early_x = [x for x in range(16) if all(commute(x, z) for _, z in axes[k:])]
        if not early and k < 7:
            early_x = [0]
        surviving = [z for z in past_z if all(commute(x, z) for x in early_x)]
        # Pure Z and pure X subspaces intersect only at the identity.
        profile.append(4 - int(math.log2(len(surviving)*len(early_x))))
    return dict(axes=[f"X{a.bit_length()}" if a else f"Z{b.bit_length()-1}Z{b.bit_length()}"
                      for a, b in axes], retained=profile, eager_peak=1+max(profile[:-1]))


def sample(path, early, reference):
    flags = ["--mbqc"] + (["--two-sided"] if early else []) + ["--shots", str(SHOTS)]
    row, outputs = run(path, "--task1", flags)
    counts = [dict((k, int(v)) for k, v in re.findall(r"^  ([01]+) : (\d+)$", s, re.M))
              for s in outputs]
    hist = counts[0]
    require(hist == counts[1] and sum(hist.values()) == SHOTS and hist.keys() <= reference.keys(), counts)
    tv = sum(abs(p - hist.get(k, 0)/SHOTS) for k, p in reference.items())/2
    require(tv < 0.05, (path, tv))
    row.update(histogram=hist, reference=reference, total_variation=tv)
    c = row["counters"]
    require(c["sessions"] == SHOTS, row)
    if path.stem.startswith("chain"):
        row["model"] = chain(path, early)
        require(c["prepared_qubits"] == 7*SHOTS and c["peak_live"] == row["model"]["eager_peak"], row)
        if early:
            require("0 T gate(s) merged, 0 deleted" in outputs[0], outputs[0])
    if path.stem.startswith(("cs_", "ccz_")):
        consumption, peak = {"cs_native": (2, 2), "cs_synth": (3, 2),
                             "ccz_native": (3, 3), "ccz_synth": (7, 4)}[path.stem]
        require((c["prepared_qubits"], c["peak_live"]) == (consumption*SHOTS, peak), row)
    return row


def main():
    runs = []
    for names in [("chain_layers", "chain_sweep"), ("cs_native", "cs_synth"),
                  ("ccz_native", "ccz_synth"), ("mixed", "mixed_synth")]:
        previous = None
        for name in names:
            path = PAPER / (name+".qasm")
            state, ref = evolve(path)
            if previous is not None:
                require(max(abs(a-b) for a, b in zip(previous, state)) < 1e-12, names)
            previous = state
            if name == "chain_layers":
                runs.append(sample(path, False, ref))
            runs.append(sample(path, True, ref))
            if name.startswith("mixed"):
                for cap in (3, 2):
                    row = estimate(path, cap, "tree", report_model=True)
                    modeled = row["modeled_peak"]
                    error = abs(row["estimate"] - ref["1"])
                    # A 99% interval can legitimately miss. Use a wider
                    # regression threshold for different standard-library RNGs.
                    limit = row["norm"] * math.sqrt(math.log(2e8)/(2*row["samples"]))
                    require(modeled <= cap and error <= limit, row)
                    row.update(reference=ref["1"], absolute_error=error,
                               sign_reference=1-2*ref["1"], sign_estimate=1-2*row["estimate"],
                               within_target=error <= 0.05, regression_limit=limit)
                    runs.append(row)
    files = [ROOT/"Makefile", *sorted((ROOT/"src").glob("*.[ch]*")),
             ROOT/"examples/compare_memory.py", ROOT/"examples/paper_checks.py"]
    digest = hashlib.sha256()
    for f in files:
        digest.update((str(f.relative_to(ROOT))+" "+sha(f)+"\n").encode())
    print(json.dumps(dict(schema=1, binary_sha256=sha(EXE), sources_sha256=digest.hexdigest(),
                          backend_flags=[[], ["--reference-backend"]],
                          platform=platform.platform(), python=sys.version.split()[0], runs=runs), indent=2))


if __name__ == "__main__":
    main()
