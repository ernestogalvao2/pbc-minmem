"""Session 2 (A2c, A5 hypothesis): exact table of the restrictions of T, CS, CS^dag, CCZ to the
cosets of every subgroup F of their axis group.

Axis coordinates x in F_2^k (x_w = eigenvalue bit of axis w). The gate is exp(i*pi*f(x)) with
f(x) a rational number of turns/2: T: x/4, CS: x0x1/2, CCZ: x0x1x2. A subgroup F <-> a subspace
V <= F_2^k of parity vectors; outcome y in F_2^dim V; the branch is the coset
{x : v_i . x = y_i}. On a coset parametrised by z in F_2^(k-r) (x = x0 + M z), the restricted
gate is exp(i*pi*g(z)), g(z) = f(x0 + M z) (exact rationals, XOR in F_2).

Classification of g on one coset (exact, phases mod 2):
    const    g(z) - g(0) = 0 mod 2 for all z                      (a branch phase)
    pauli    g(z) - g(0) = affine-linear Boolean (in {0,1}) mod 2  (a Pauli up to phase)
    clifford second differences in {0,1} mod 2, first differences in (1/2)Z mod 2 (S, CZ type)
    nonclif  otherwise
Prints, for every gate, rank r and V: the type of each branch and the explicit restriction
(S / CZ / Z exponents on the remaining coordinates). Asserts the statements of the note:
    (H1) every rank-1 restriction of CS, CS^dag, CCZ is non-Pauli on at least one branch;
    (H2) every rank-2 restriction of CCZ is a Pauli (or constant) on every branch;
    (H3) rank r = k: constant on every branch (deletion);
    (H4) explicit forms: CS, V = <e0+e1>: S^(1 xor y) on the remaining axis; etc.
CONTROL (must FAIL): the same with integer addition instead of XOR in x = x0 + M z
(the S^(1+y) slip), which must contradict (H4).
Usage: quantum-venv/bin/python restrict_enum.py
"""
from fractions import Fraction as Fr
from itertools import product

GATES = {
    "t":    (1, lambda x: Fr(x[0], 4)),
    "tdg":  (1, lambda x: Fr(-x[0], 4)),
    "cs":   (2, lambda x: Fr(x[0] * x[1], 2)),
    "csdg": (2, lambda x: Fr(-x[0] * x[1], 2)),
    "ccz":  (3, lambda x: Fr(x[0] * x[1] * x[2], 1)),
}


def vecs(k):
    return [tuple(v) for v in product((0, 1), repeat=k)]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v)) % 2


def subspaces(k):
    """all subspaces of F_2^k, as frozensets of vectors, with a basis."""
    out = {}
    for r in range(k + 1):
        for basis in product([v for v in vecs(k) if any(v)], repeat=r):
            span = {tuple([0] * k)}
            ok = True
            for b in basis:
                if b in span:
                    ok = False
                    break
                span |= {tuple((a + c) % 2 for a, c in zip(s, b)) for s in span}
            if ok:
                fs = frozenset(span)
                if fs not in out:
                    out[fs] = list(basis)
    return out


def mod2(q):
    return q - 2 * (q // 2) if q >= 0 else q - 2 * ((q.numerator // q.denominator) // 2)


def m2(q):
    q = Fr(q)
    return q - 2 * Fr(int(q // 2))


def classify(g, d):
    zs = vecs(d)
    z0 = tuple([0] * d)
    diff = {z: m2(g[z] - g[z0]) for z in zs}
    if all(diff[z] == 0 for z in zs):
        return "const"
    # pauli: diff is an F_2-linear Boolean function (values in {0,1})
    if all(diff[z] in (0, 1) for z in zs):
        lin = all(m2(diff[tuple((a + b) % 2 for a, b in zip(u, v))] - diff[u] - diff[v]) == 0
                  for u in zs for v in zs)
        if lin:
            return "pauli"
    # clifford: first differences multiples of 1/2, second differences multiples of 1
    # (and third differences 0 mod 2); exact
    def D(z, *us):
        s = Fr(0)
        n = len(us)
        for mask in range(1 << n):
            w = list(z)
            for i in range(n):
                if mask >> i & 1:
                    w = [(a + b) % 2 for a, b in zip(w, us[i])]
            s += (-1) ** (n - bin(mask).count("1")) * g[tuple(w)]
        return m2(s)
    if all(D(z, u) * 2 == int(D(z, u) * 2) for z in zs for u in zs) and \
       all(D(z, u, v) == int(D(z, u, v)) for z in zs for u in zs for v in zs) and \
       all(D(z, u, v, w) == 0 for z in zs for u in zs for v in zs for w in zs):
        return "clifford"
    return "nonclifford"


def restrictions(name, xor=True):
    k, f = GATES[name]
    table = {}
    for span, basis in subspaces(k).items():
        r = len(basis)
        if r == 0:
            continue
        # V^perp: directions inside a coset
        perp = [u for u in vecs(k) if all(dot(u, b) == 0 for b in basis)]
        # basis of V^perp
        pb = list(subspaces(k).get(frozenset(perp), []))
        d = len(pb)
        rows = []
        for y in vecs(r):
            pts = [x for x in vecs(k) if all(dot(x, b) == yi for b, yi in zip(basis, y))]
            x0 = min(pts)
            g = {}
            for z in vecs(d):
                if xor:
                    x = list(x0)
                    for zi, u in zip(z, pb):
                        if zi:
                            x = [(a + c) % 2 for a, c in zip(x, u)]
                else:  # CONTROL: integer addition, then reduce each coordinate to {0,1} by min(.,1)
                    x = list(x0)
                    for zi, u in zip(z, pb):
                        if zi:
                            x = [min(a + c, 1) for a, c in zip(x, u)]
                g[z] = f(tuple(x))
            rows.append((y, classify(g, d), {z: m2(g[z] - g[tuple([0] * d)]) for z in vecs(d)}))
        table[tuple(basis)] = (r, pb, rows)
    return table


def main():
    fails = 0
    for name in GATES:
        k, _ = GATES[name]
        tab = restrictions(name)
        print(f"== {name} (k={k})")
        for basis, (r, pb, rows) in sorted(tab.items(), key=lambda t: (t[1][0], t[0])):
            types = [t for _, t, _ in rows]
            print(f"  r={r} V=<{','.join(''.join(map(str, b)) for b in basis)}> "
                  f"dirs=<{','.join(''.join(map(str, u)) for u in pb)}> types={types}")
            if r == k and any(t != "const" for t in types):
                fails += 1; print("   FAIL H3")
            if name in ("cs", "csdg", "ccz") and r == 1 and \
               not any(t in ("clifford",) for t in types):
                fails += 1; print("   FAIL H1")
            if name == "ccz" and r == 2 and any(t not in ("const", "pauli") for t in types):
                fails += 1; print("   FAIL H2")
            if any(t == "nonclifford" for t in types) and name not in ("t", "tdg"):
                fails += 1; print("   FAIL: non-Clifford restriction")
    # H4 explicit forms (phase in units of pi as a function of the remaining coordinate)
    def form(name, basis, xor=True):
        tab = restrictions(name, xor)
        return {y: tuple(v for _, v in sorted(ph.items())) for y, _, ph in tab[basis][2]}
    expect = {
        ("cs", ((1, 1),)): {(0,): (0, Fr(1, 2)), (1,): (0, 0)},          # S^(1 xor y)
        ("cs", ((1, 0),)): {(0,): (0, 0), (1,): (0, Fr(1, 2))},          # S^y
        ("ccz", ((1, 1, 1),)): {(0,): (0, 0, 0, 0), (1,): (0, 0, 0, 1)},  # CZ^y
        ("ccz", ((1, 1, 0),)): {(0,): (0, 0, 0, 1), (1,): (0, 0, 0, 0)},  # CZ^(1 xor y)
    }
    for (name, basis), want in expect.items():
        got = form(name, basis)
        ok = got == want
        fails += not ok
        print(f"H4 {name} V={basis}: {'ok' if ok else 'FAIL'} {got}")
    print("TOTAL FAILS (must be 0):", fails)
    # CONTROL
    bad = sum(form(n, b, xor=False) != w for (n, b), w in expect.items())
    print(f"CONTROL (integer addition instead of XOR): {bad} of {len(expect)} explicit forms wrong "
          f"(must be > 0)")


if __name__ == "__main__":
    main()
