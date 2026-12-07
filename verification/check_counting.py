"""Session 2b: independent check of the counting results P1--P7 (sections/counting.tex).

Abstract PBC model, unsigned Paulis as ints (bit i = X on qubit i, bit N+i = Z on qubit i).
Random circuits on n data qubits (H, S, Sdg, CX, and magic gates T, Tdg, CS, CSdg, CCZ, and
rotations P(theta) as repeat-until-success ladders: generic angle with cap L, or dyadic angle
pi*a/2^m with L = m-1 rungs and a final S^a after L failures). Readouts: a random nonempty set M,
processed after the last gadget. A shot: process the gadget measurements in circuit order, then
the readouts; P_k = Z of the measured qubit back-propagated through the shot's Clifford ops so far
(data gates, gadget CNOTs, corrections chosen by earlier outcomes). Classification by the tracked
group G (start <Z_data>): anticommuting (outcome set to 0), dependent (in G), quantum (outcome
uniform random, G gains P_k). Corrections: C_s = diag e^{i[f(x)-f(x xor s)]} on the block wires,
applied right after the block, as a symplectic map z ^= Gamma x (Gamma from first and second
differences of the phase function in units of pi/4).

Checks per circuit (several random shots + the reference shot, all outcomes 0):
  P1   g-(n-m) <= r <= g ; r = g if m = n ; eager register g_k - r_k <= n - m'_k at every step
  P2   A <= n ; g + m = r + A + D
  P3   ladders: no rung is dependent; only the first rung anticommutes; if it does the ladder
       stops; later rungs are quantum
  P4   (no rotations) classification identical to the reference in every shot, and
       G_k(shot) = D_b G_k(ref) D_b with D_b = the corrections moved to the magic qubits
  P5   A = n - rank S_Delta (dephased skeleton) ; r = g - (n - m - s)
  P6   (a) step anticommutes iff x_k not in span of earlier x ; (b) dependent criterion ;
       closed form: A = rank[x(w) x(v)], D = m - rank[x(v_k); omega(v_k, w_j)]
  P7   phase-polynomial circuits: A = rank of the parity list of Prop. P7
Planted errors (each must fail somewhere): D_b = identity (P4); closed-form D without the omega
rows (P6); P7 without the S contributions; P5 with s = rank S_Delta instead of the restriction.
Usage: quantum-venv/bin/python check_counting.py [n_circ] [seed] [shots]
"""
import sys
import numpy as np

NC = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
SHOTS = int(sys.argv[3]) if len(sys.argv) > 3 else 8

# phase functions in units of pi/4 (mod 8) on block bits x (tuple)
PH = {
    "t": lambda x: x[0], "tdg": lambda x: -x[0],
    "cs": lambda x: 2 * x[0] * x[1], "csdg": lambda x: -2 * x[0] * x[1],
    "ccz": lambda x: 4 * x[0] * x[1] * x[2],
}
K = {"t": 1, "tdg": 1, "cs": 2, "csdg": 2, "ccz": 3}


def gamma_of(fn, k, s):
    """Gamma (k x k over F2) of the correction C_s = diag e^{i pi/4 [f(x) - f(x^s)]}."""
    def g(x):
        return (fn(x) - fn(tuple(a ^ b for a, b in zip(x, s)))) % 8
    z = tuple([0] * k)
    e = [tuple(1 if i == w else 0 for i in range(k)) for w in range(k)]
    G = np.zeros((k, k), int)
    for a in range(k):
        d = (g(e[a]) - g(z)) % 8
        assert d % 2 == 0, "correction not Clifford"
        G[a, a] = (d // 2) % 2
        for b in range(a + 1, k):
            eab = tuple(1 if i in (a, b) else 0 for i in range(k))
            dd = (g(eab) - g(e[a]) - g(e[b]) + g(z)) % 8
            assert dd % 4 == 0
            G[a, b] = G[b, a] = (dd // 4) % 2
    return G


class Sym:
    def __init__(self, N):
        self.N = N

    def x(self, P, q): return (P >> q) & 1
    def z(self, P, q): return (P >> (self.N + q)) & 1

    def flipx(self, P, q): return P ^ (1 << q)
    def flipz(self, P, q): return P ^ (1 << (self.N + q))

    def sp(self, P, Q):
        N, m = self.N, (1 << self.N) - 1
        return (((P & m) & (Q >> N)) ^ ((P >> N) & (Q & m))).bit_count() & 1

    def Z(self, q): return 1 << (self.N + q)

    # conjugation maps (unsigned; each is its own inverse up to sign except H/S which we
    # apply in the right direction; unsigned H and S maps are involutions up to sign anyway)
    def h(self, P, q):
        xb, zb = self.x(P, q), self.z(P, q)
        if xb != zb:
            P = self.flipx(self.flipz(P, q), q)
        return P

    def s(self, P, q):
        return self.flipz(P, q) if self.x(P, q) else P

    def cx(self, P, c, t):
        if self.x(P, c):
            P = self.flipx(P, t)
        if self.z(P, t):
            P = self.flipz(P, c)
        return P

    def diag(self, P, wires, G):
        for a, wa in enumerate(wires):
            par = 0
            for b, wb in enumerate(wires):
                if G[a, b]:
                    par ^= self.x(P, wb)
            if par:
                P = self.flipz(P, wa)
        return P

    def apply(self, P, op):
        kind = op[0]
        if kind == "h": return self.h(P, op[1])
        if kind == "s": return self.s(P, op[1])
        if kind == "cx": return self.cx(P, op[1], op[2])
        if kind == "diag": return self.diag(P, op[1], op[2])
        raise ValueError(kind)


def reduce(basis, v):
    for p in sorted(basis, reverse=True):
        if (v >> p) & 1:
            v ^= basis[p]
    return v


def add(basis, v):
    v = reduce(basis, v)
    if v:
        basis[v.bit_length() - 1] = v
        return True
    return False


def rank(vecs):
    b = {}
    return sum(add(b, v) for v in vecs)


def span_eq(A, B):
    return rank(A) == rank(B) == rank(list(A) + list(B))


# ------------------------------------------------------------------ circuits
def random_circuit(n, depth, rot=True, tonly=False):
    ops = []
    for q in range(n):
        if rng.random() < 0.5:
            ops.append(("h", q))
    for _ in range(depth):
        r = rng.random()
        if r < 0.2:
            ops.append(("h", int(rng.integers(n))))
        elif r < 0.3:
            ops.append(("s", int(rng.integers(n))))
        elif r < 0.52 and n > 1:
            a, b = rng.choice(n, 2, replace=False); ops.append(("cx", int(a), int(b)))
        elif r < 0.7 or tonly:
            ops.append(("magic", str(rng.choice(["t", "tdg"])), (int(rng.integers(n)),)))
        elif r < 0.8 and n > 1:
            ops.append(("magic", str(rng.choice(["cs", "csdg"])), tuple(int(x) for x in rng.choice(n, 2, replace=False))))
        elif r < 0.88 and n > 2:
            ops.append(("magic", "ccz", tuple(int(x) for x in rng.choice(n, 3, replace=False))))
        elif rot:
            dy = rng.random() < 0.5
            L = int(rng.integers(2, 4)) if dy else int(rng.integers(1, 5))
            ops.append(("ladder", "dyadic" if dy else "generic", int(rng.integers(n)), L))
    meas = sorted(int(x) for x in rng.choice(n, int(rng.integers(1, n + 1)), replace=False))
    return ops, meas


def phasepoly_circuit(n, depth):
    """H all; CX / S / Sdg / magic in the middle; final H on a random subset at random times;
    no gate touches a qubit after its final H."""
    ops = [("h", q) for q in range(n)]
    done = set()
    for _ in range(depth):
        alive = [q for q in range(n) if q not in done]
        if not alive:
            break
        r = rng.random()
        if r < 0.3 and len(alive) > 1:
            a, b = rng.choice(alive, 2, replace=False); ops.append(("cx", int(a), int(b)))
        elif r < 0.45:
            ops.append(("s", int(rng.choice(alive))))
        elif r < 0.75:
            ops.append(("magic", str(rng.choice(["t", "tdg"])), (int(rng.choice(alive)),)))
        elif r < 0.85 and len(alive) > 1:
            ops.append(("magic", "cs", tuple(int(x) for x in rng.choice(alive, 2, replace=False))))
        elif r < 0.9 and len(alive) > 2:
            ops.append(("magic", "ccz", tuple(int(x) for x in rng.choice(alive, 3, replace=False))))
        elif r < 0.97:
            q = int(rng.choice(alive)); ops.append(("h", q)); done.add(q)
    meas = sorted(int(x) for x in rng.choice(n, int(rng.integers(1, n + 1)), replace=False))
    return ops, meas


def magic_count(ops):
    t = 0
    for op in ops:
        if op[0] == "magic": t += K[op[1]]
        elif op[0] == "ladder": t += op[3]
    return t


# ------------------------------------------------------------------ one shot
def run_shot(n, ops, meas, outcomes="random", D_ref=None):
    """Returns a dict with the classification sequence, groups after each step, counts, etc.
    outcomes: 'random' (quantum gadget outcomes uniform) or 'zero' (reference)."""
    t = magic_count(ops)
    N = n + t
    S = Sym(N)
    hist = []          # Clifford ops of the shot so far (as symplectic ops)
    G = {}             # tracked group basis
    for q in range(n):
        add(G, S.Z(q))
    Gl = [S.Z(q) for q in range(n)]   # generator list (for anticommute updates)
    nxt = n
    steps = []         # (kind, tag, P)
    groups = []
    xs = []
    procP = []
    corr = []          # (magic qubits of block, Gamma) for D_b
    g = r = A = D = 0
    ladder_info = []
    eager = []
    m_done = 0

    def backprop(P):
        for op in reversed(hist):
            P = S.apply(P, op)
        return P

    def process(P, tag):
        nonlocal G, Gl, g, r, A, D
        anti = [h for h in Gl if S.sp(h, P)]
        x = P & ((1 << n) - 1)
        if anti:
            kind = "anti"
            piv = anti[0]
            newl = [(h ^ piv) if S.sp(h, P) else h for h in Gl if h != piv]
            Gl = newl + [P]
            A += 1
        else:
            if reduce(G, P) == 0:
                kind = "dep"; D += 1
            else:
                kind = "quant"; r += 1
                Gl = Gl + [P]
        G = {}
        for h in Gl:
            add(G, h)
        steps.append((kind, tag, P)); xs.append(x); procP.append(P)
        groups.append(list(Gl))
        return kind

    for op in ops:
        if op[0] in ("h", "s"):
            hist.append((op[0], op[1]))
        elif op[0] == "cx":
            hist.append(op)
        elif op[0] == "magic":
            kind, wires = op[1], op[2]
            k = len(wires)
            ms = list(range(nxt, nxt + k)); nxt += k
            for w, mq in zip(wires, ms):
                hist.append(("cx", w, mq))
            svec = []
            for w, mq in zip(wires, ms):
                P = backprop(S.Z(mq))
                c = process(P, ("gad", kind))
                g += 1
                if c == "quant" and outcomes == "random":
                    svec.append(int(rng.integers(2)))
                else:
                    svec.append(0)
                eager.append((g - r, n - m_done))
            if any(svec):
                Gm = gamma_of(PH[kind], k, tuple(svec))
                hist.append(("diag", list(wires), Gm))
                corr.append((ms, Gm))
        elif op[0] == "ladder":
            _, typ, d, L = op
            ms = list(range(nxt, nxt + L)); nxt += L
            kinds = []
            for j in range(L):
                hist.append(("cx", d, ms[j]))
                P = backprop(S.Z(ms[j]))
                c = process(P, ("rung", j))
                g += 1
                kinds.append(c)
                eager.append((g - r, n - m_done))
                if c == "anti":
                    break                     # outcome chosen = success
                fail = (outcomes == "random") and rng.integers(2) == 1
                if not fail:
                    break
            else:
                if typ == "dyadic":
                    hist.append(("s", d))     # final S^a after L failures
            ladder_info.append(kinds)
    for q in meas:
        P = backprop(S.Z(q))
        process(P, ("out", q))
        m_done += 1
        eager.append((g - r, n - m_done))
    return dict(N=N, n=n, t=t, g=g, r=r, A=A, D=D, m=len(meas), steps=steps, groups=groups,
                xs=xs, procP=procP, corr=corr, ladders=ladder_info, eager=eager, S=S)


# ------------------------------------------------------------------ dephased skeleton
def skeleton(n, ops, meas):
    S = Sym(n)
    Gl = [S.Z(q) for q in range(n)]

    def fwd(P, op):
        return S.apply(P, op)          # unsigned forward maps equal the backward ones here

    def deph(Gl, q):
        Zq = S.Z(q)
        anti = [h for h in Gl if S.sp(h, Zq)]
        if not anti:
            return Gl
        piv = anti[0]
        return [(h ^ piv) if S.sp(h, Zq) else h for h in Gl if h != piv]

    for op in ops:
        if op[0] in ("h", "s"):
            Gl = [fwd(P, (op[0], op[1])) for P in Gl]
        elif op[0] == "cx":
            Gl = [fwd(P, op) for P in Gl]
        elif op[0] == "magic":
            for w in op[2]:
                Gl = deph(Gl, w)
        elif op[0] == "ladder":
            Gl = deph(Gl, op[2])
    for q in meas:
        Gl = deph(Gl, q)
    rk = rank(Gl)
    unm = [q for q in range(n) if q not in meas]
    mask = 0
    for q in unm:
        mask |= (1 << q) | (1 << (n + q))
    s = rank([P & mask for P in Gl])
    return rk, s


# ------------------------------------------------------------------ closed form (reference frame)
def closed_form(n, ops, meas, drop_omega=False):
    S = Sym(n)
    hist = []
    ws = []
    for op in ops:
        if op[0] in ("h", "s", "cx"):
            hist.append(op if op[0] == "cx" else (op[0], op[1]))
        elif op[0] in ("magic", "ladder"):
            wires = op[2] if op[0] == "magic" else (op[2],)
            for w in wires:
                P = S.Z(w)
                for o in reversed(hist):
                    P = S.apply(P, o)
                ws.append(P)
    vs = []
    for q in meas:
        P = S.Z(q)
        for o in reversed(hist):
            P = S.apply(P, o)
        vs.append(P)
    xm = (1 << n) - 1
    A = rank([P & xm for P in ws] + [P & xm for P in vs])
    cols = []
    for v in vs:
        c = v & xm
        if not drop_omega:
            for j, w in enumerate(ws):
                if S.sp(v, w):
                    c |= 1 << (n + j)
        cols.append(c)
    D = len(meas) - rank(cols)
    return A, D


# ------------------------------------------------------------------ P7 parity formula
def p7_rank(n, ops, meas, drop_s=False):
    """parities over y in F2^n: wire values L (list of ints, bit i = y_i) after the first H layer."""
    L = [1 << q for q in range(n)]
    start = n  # first n ops are the H layer
    vecs = []
    sgates = []          # (time, parity) of S/Sdg gates
    final_h = {}
    for ti, op in enumerate(ops[start:]):
        if op[0] == "cx":
            L[op[2]] ^= L[op[1]]
        elif op[0] == "s":
            sgates.append((ti, L[op[1]]))
        elif op[0] == "magic":
            for w in op[2]:
                vecs.append(L[w])
        elif op[0] == "h":
            final_h[op[1]] = (ti, list(L))
    for k in meas:
        if k not in final_h:
            vecs.append(L[k])
        else:
            tk, Lk = final_h[k]
            # u_k: change of y that flips wire k alone at time tk: solve Lk[w](u) = [w == k]
            M = [Lk[w] for w in range(n)]
            u = solve_unit(M, k, n)
            acc = 0
            if not drop_s:
                for ts_, par in sgates:
                    if ts_ < tk and (bin(par & u).count("1") & 1):
                        acc ^= par
            vecs.append(acc)
    return rank(vecs)


def solve_unit(M, k, n):
    """find u in F2^n with popcount(M[w] & u) % 2 == [w == k] (M invertible)."""
    for u in range(1 << n):
        if all((bin(M[w] & u).count("1") & 1) == (1 if w == k else 0) for w in range(n)):
            return u
    raise ValueError("singular")


# ------------------------------------------------------------------ main
def apply_Db(S, P, corr):
    for ms, Gm in corr:
        P = S.diag(P, ms, Gm)
    return P


def main():
    st = {}

    def inc(k, v=1):
        st[k] = st.get(k, 0) + v

    for c in range(NC):
        n = int(rng.integers(2, 6))
        fam = c % 4
        if fam == 3:
            ops, meas = phasepoly_circuit(n, int(rng.integers(8, 30)))
            rot = False
        else:
            rot = fam == 2
            ops, meas = random_circuit(n, int(rng.integers(8, 30)), rot=rot, tonly=(fam == 0))
        if magic_count(ops) == 0:
            continue
        inc("circuits")
        m = len(meas)
        ref = run_shot(n, ops, meas, "zero")
        rkD, s = skeleton(n, ops, meas)
        Acf, Dcf = closed_form(n, ops, meas)
        Acf2, Dcf2 = closed_form(n, ops, meas, drop_omega=True)
        if fam == 3:
            inc("p7_circuits")
            inc("p7_ok" if p7_rank(n, ops, meas) == ref["A"] else "P7_FAIL")
            inc("p7_ctrl_caught" if p7_rank(n, ops, meas, drop_s=True) != ref["A"] else "p7_ctrl_silent")
        inc("ctrl_P6_caught" if Dcf2 != ref["D"] else "ctrl_P6_silent")
        inc("ctrl_P5_caught" if ref["r"] != ref["g"] - (n - m - rkD) else "ctrl_P5_silent")
        for sh in range(SHOTS + 1):
            res = ref if sh == 0 else run_shot(n, ops, meas, "random")
            inc("shots")
            g, r, A, D = res["g"], res["r"], res["A"], res["D"]
            # P1, P2
            ok1 = (g - (n - m) <= r <= g) and (m < n or r == g)
            ok1 &= all(e <= b for e, b in res["eager"])
            inc("p1_ok" if ok1 else "P1_FAIL")
            inc("p2_ok" if (A <= n and g + m == r + A + D) else "P2_FAIL")
            # P3
            for kinds in res["ladders"]:
                inc("ladders")
                ok3 = all(k != "dep" for k in kinds)
                ok3 &= all(k != "anti" for k in kinds[1:])
                ok3 &= (kinds[0] != "anti") or len(kinds) == 1
                inc("p3_ok" if ok3 else "P3_FAIL")
            # P5
            inc("p5_ok" if (A == n - rkD and r == g - (n - m - s)) else "P5_FAIL")
            # P6 (a), (b) step by step
            basis = {}
            Sx = res["S"]
            okab = True
            for k, (kind, tag, P) in enumerate(res["steps"]):
                x = res["xs"][k]
                pivot = add(dict(basis), x) if False else (reduce(basis, x) != 0)
                okab &= (kind == "anti") == pivot
                if kind != "anti":
                    # dependent iff P in Z(span x_<k ^perp) + span P_<k  (unsigned)
                    xsp = res["xs"][:k]
                    perp = [b for b in range(1 << n) if all(bin(b & xx).count("1") % 2 == 0 for xx in xsp)]
                    gens = [b << Sx.N for b in perp_basis(perp, n)] + res["procP"][:k]
                    inG = rank(gens + [P]) == rank(gens)
                    okab &= (kind == "dep") == inG
                add(basis, x)
            inc("p6ab_ok" if okab else "P6ab_FAIL")
            inc("p6cf_ok" if (A == Acf and D == Dcf) else "P6cf_FAIL")
            # P4 (no rotations)
            if not rot:
                same = [k for k, *_ in res["steps"]] == [k for k, *_ in ref["steps"]]
                okg = same and all(
                    span_eq([apply_Db(Sx, P, res["corr"]) for P in Gr], Gs)
                    for Gr, Gs in zip(ref["groups"], res["groups"]))
                inc("p4_ok" if okg else "P4_FAIL")
                if res["corr"]:
                    bad = not all(span_eq(Gr, Gs) for Gr, Gs in zip(ref["groups"], res["groups"]))
                    inc("ctrl_P4_caught" if bad else "ctrl_P4_silent")
    for k in sorted(st):
        print(f"{k:22s} {st[k]}")
    fails = sum(v for k, v in st.items() if k.isupper() or "FAIL" in k)
    print("TOTAL FAILS (must be 0):", fails)


def perp_basis(perp, n):
    b = {}
    out = []
    for v in perp:
        if add(b, v):
            out.append(v)
    return out


if __name__ == "__main__":
    main()
