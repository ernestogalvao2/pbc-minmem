#!/usr/bin/env python3
"""Independent verification of lazy compressed live-register shot- and frame-invariance
with T, CS, CCZ, RUS ladders (generic + dyadic S^a), and mid-circuit Pauli measurements (n_a >= 0).
"""
import random

def sp(a, b):
    return ((a[0] & b[1]).bit_count() ^ (a[1] & b[0]).bit_count()) & 1

def pmul(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1])

def conj_gate(P, g, qs):
    x, z = P
    if g == "h":
        q = qs[0]
        xb, zb = (x >> q) & 1, (z >> q) & 1
        if xb != zb:
            x ^= 1 << q
            z ^= 1 << q
    elif g == "s":
        q = qs[0]
        if (x >> q) & 1:
            z ^= 1 << q
    elif g == "z":
        pass
    elif g == "cx":
        a, b = qs
        if (x >> a) & 1:
            x ^= 1 << b
        if (z >> b) & 1:
            z ^= 1 << a
    elif g == "cz":
        a, b = qs
        if (x >> a) & 1:
            z ^= 1 << b
        if (x >> b) & 1:
            z ^= 1 << a
    return (x, z)

def backprop(meas_q, gates_before):
    P = (0, 1 << meas_q)
    for g, qs in reversed(gates_before):
        P = conj_gate(P, g, qs)
    return P

def gf2_span_basis(vecs):
    piv = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return piv

def gf2_in_span(piv, v):
    x = v
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            return False
    return True

def run_shot(n, n_a, circuit, shot_rng, is_ref=False, break_non_diag=False):
    """Simulate a shot in the shot model:
    circuit is list of ops:
      ('cliff', g, qs)
      ('block', kind, qs)  where kind in ('t', 'cs', 'ccz')
      ('ladder', d, dyadic_bool, max_len)
      ('aux_meas', pauli_str_list, aux_idx)  # mid-circuit Pauli measurement via aux qubit n + aux_idx
    Followed by readouts on subset M of data qubits.
    """
    N0 = n + n_a
    # Pre-assign magic qubit indices dynamically as encountered
    # We'll track gates_so_far, blocks (id -> list of magic qubits), and raw Paulis
    gates = []
    magic_next = N0
    # Track V-gate frame online (unsigned Paulis)
    # Initial stabilizers: Z_0 .. Z_{N0-1}
    pivots_ac = []  # list of (pivot_idx, Q_ac) where V = transvection along Z_{pivot_idx} * Q_ac
    used_piv = set()
    quantum_Q = []  # V-frame quantum Paulis (unsigned)
    # Also track raw Paulis and group G_k
    raw_P = []
    steps_meta = []  # ('block', blk_id, wire_idx) or ('ladder', lad_id, rung_idx) or ('aux', aux_id) or ('readout', q)
    block_of_magic = {}  # magic_q -> (kind_id, is_extra_rung)
    block_size_map = {}

    def apply_V_all(P):
        R = P
        for pidx, Qac in pivots_ac:
            if (R[0] >> pidx) & 1:
                # since R commutes with Qac, sympl(R, Z_pidx * Qac) = x_{pidx}(R)
                R = pmul(R, (Qac[0], Qac[1] ^ (1 << pidx)))
        return R

    def check_dep(Q_magic, q_basis):
        # Q_magic is (mx, mz) as single integer
        return gf2_in_span(q_basis, Q_magic)

    q_basis = {}
    step_records = []  # (meta, cls, Q_vframe, raw_P_k)

    def process_meas(meas_q, meta):
        P = backprop(meas_q, gates)
        raw_P.append(P)
        Q = apply_V_all(P)
        # Check data+aux X bits: lowest bit in 0..N0-1
        x_da = Q[0] & ((1 << N0) - 1)
        if x_da:
            pidx = (x_da & -x_da).bit_length() - 1
            assert pidx not in used_piv
            used_piv.add(pidx)
            pivots_ac.append((pidx, Q))
            cls = "AC"
            out = 0 if meta[0] in ("block", "ladder") else shot_rng.randrange(2)
        else:
            # Strip data+aux Z
            mask_m = ~((1 << N0) - 1)
            mx = Q[0] & mask_m
            mz = Q[1] & mask_m
            key = (mx << 128) | mz  # assuming total qubits < 128
            if key == 0 or gf2_in_span(q_basis, key):
                cls = "DEP"
                out = 0
            else:
                cls = "Q"
                # insert into q_basis
                v = key
                while v:
                    p = v.bit_length() - 1
                    if p in q_basis:
                        v ^= q_basis[p]
                    else:
                        q_basis[p] = v
                        break
                quantum_Q.append(Q)
                out = 0 if is_ref else shot_rng.randrange(2)
        step_records.append((meta, cls, Q, P))
        return cls, out

    blk_counter = 0
    for op in circuit["ops"]:
        kind = op[0]
        if kind == "cliff":
            gates.append((op[1], op[2]))
        elif kind == "block":
            bkind, qs = op[1], op[2]
            bid = ("blk", blk_counter)
            blk_counter += 1
            k = len(qs)
            mqs = [magic_next + u for u in range(k)]
            magic_next += k
            block_size_map[bid] = k
            for m in mqs:
                block_of_magic[m] = bid
                gates.append(("cx", (qs[mqs.index(m)], m)))
            outs = []
            for u, m in enumerate(mqs):
                cls, out = process_meas(m, ("block", bid, u))
                outs.append(out)
            # Apply diagonal Clifford correction based on outs
            if not is_ref:
                if bkind == "t":
                    if outs[0]:
                        gates.append(("s", (qs[0],)))
                        if break_non_diag:
                            gates.append(("h", (qs[0],)))
                elif bkind == "cs":
                    if outs[0]:
                        gates.append(("cz", (qs[0], qs[1])))
                        gates.append(("s", (qs[1],)))
                    if outs[1]:
                        gates.append(("cz", (qs[0], qs[1])))
                        gates.append(("s", (qs[0],)))
                elif bkind == "ccz":
                    if outs[0]:
                        gates.append(("cz", (qs[1], qs[2])))
                    if outs[1]:
                        gates.append(("cz", (qs[0], qs[2])))
                    if outs[2]:
                        gates.append(("cz", (qs[0], qs[1])))
        elif kind == "ladder":
            d, dyadic, max_len = op[1], op[2], op[3]
            lid = blk_counter
            blk_counter += 1
            n_rungs = 0
            for rung in range(max_len):
                m = magic_next
                magic_next += 1
                rbid = ("lad", lid, rung)
                block_size_map[rbid] = 1
                block_of_magic[m] = rbid
                gates.append(("cx", (d, m)))
                cls, out = process_meas(m, ("ladder", lid, rung))
                n_rungs += 1
                if cls == "AC":
                    assert out == 0
                    break
                if is_ref:
                    break
                if out == 0:
                    break
            else:
                # All max_len rungs failed!
                if dyadic and not is_ref:
                    # Apply S^a (a=1 gives S)
                    gates.append(("s", (d,)))
        elif kind == "aux_meas":
            pauli_spec, aidx = op[1], op[2]
            aq = n + aidx
            # Basis change -> CNOTs onto aq -> measure aq -> undo basis change
            for pchar, q in pauli_spec:
                if pchar == "X":
                    gates.append(("h", (q,)))
                elif pchar == "Y":
                    gates.append(("s", (q,)))
                    gates.append(("h", (q,)))
            for pchar, q in pauli_spec:
                gates.append(("cx", (q, aq)))
            process_meas(aq, ("aux", aidx))
            for pchar, q in reversed(pauli_spec):
                if pchar == "X":
                    gates.append(("h", (q,)))
                elif pchar == "Y":
                    gates.append(("h", (q,)))
                    gates.append(("s", (q,)))

    for q in circuit["readouts"]:
        process_meas(q, ("readout", q))

    return step_records, block_of_magic, block_size_map, N0, magic_next

def eval_frames(step_records, block_of_magic, block_size_map, N0, magic_next, rng, per_qubit=False):
    """Evaluate 3 frames on step_records:
      0: V-gate frame as-is
      1: Greedy-like frame (try XOR with each earlier quantum Pauli reducing weight)
      2: Random adversarial zero-data-X frame (XOR random subset of earlier quantum Paulis)
    Returns for each frame: (peak_live, list of (step_key, live_during, live_after, active_non_extra_blocks))
    """
    results = []
    for mode in (0, 1, 2):
        active = set()
        activated_q = 0
        n_meas = 0
        peak = 0
        prev_q = []
        trace = []
        for meta, cls, Q, _ in step_records:
            if cls == "Q":
                cur = Q
                if mode == 1 and prev_q:
                    # greedy 1-step weight reduction on magic qubits
                    def mwt(P):
                        mx = P[0] >> N0
                        mz = P[1] >> N0
                        return (mx | mz).bit_count()
                    best_w = mwt(cur)
                    for pq in prev_q:
                        cand = pmul(cur, pq)
                        w = mwt(cand)
                        if w < best_w:
                            best_w = w
                            cur = cand
                elif mode == 2 and prev_q:
                    for pq in prev_q:
                        if rng.randrange(2):
                            cur = pmul(cur, pq)
                prev_q.append(cur)
                # Activate touched blocks (or qubits if per_qubit=True)
                mx = cur[0] >> N0
                mz = cur[1] >> N0
                touched = mx | mz
                for j in range(magic_next - N0):
                    if (touched >> j) & 1:
                        m = N0 + j
                        key = m if per_qubit else block_of_magic[m]
                        if key not in active:
                            active.add(key)
                            activated_q += 1 if per_qubit else block_size_map[key]
                live_during = activated_q - n_meas
                peak = max(peak, live_during)
                n_meas += 1
                live_after = activated_q - n_meas
            else:
                live_during = activated_q - n_meas
                live_after = activated_q - n_meas
            # Record at non-extra-rung steps
            is_extra = (meta[0] == "ladder" and meta[2] > 0)
            if not is_extra:
                non_extra_act = frozenset(k for k in active if not (isinstance(k, tuple) and k[0] == "lad" and k[2] > 0))
                trace.append((meta, cls, live_during, live_after, non_extra_act))
            else:
                # Extra rung must match rung 0's live_during and live_after!
                prev_meta, prev_cls, prev_ld, prev_la, _ = trace[-1]
                assert prev_meta[0] == "ladder" and prev_meta[1] == meta[1]
                assert live_during == prev_ld, f"Extra rung live_during mismatch: {live_during} vs {prev_ld}"
                assert live_after == prev_la, f"Extra rung live_after mismatch: {live_after} vs {prev_la}"
        results.append((peak, trace))
    return results

def gen_circuit(rng):
    n = rng.choice([3, 4, 5])
    n_a = rng.choice([0, 1, 2])
    ops = [("cliff", "h", (q,)) for q in range(n)]
    aux_used = 0
    for step in range(rng.randint(5, 9)):
        for _ in range(rng.randint(1, 3)):
            g = rng.choice(["h", "s", "cx"])
            ops.append(("cliff", g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
        if aux_used < n_a and rng.random() < 0.25:
            wt = rng.randint(1, min(3, n))
            qs = rng.sample(range(n), wt)
            spec = [(rng.choice(["X", "Y", "Z"]), q) for q in qs]
            ops.append(("aux_meas", spec, aux_used))
            aux_used += 1
        else:
            choice = rng.choice(["t", "cs", "ccz", "ladder_gen", "ladder_dyad"])
            if choice == "t":
                ops.append(("block", "t", (rng.randrange(n),)))
            elif choice == "cs":
                ops.append(("block", "cs", tuple(rng.sample(range(n), 2))))
            elif choice == "ccz":
                ops.append(("block", "ccz", tuple(rng.sample(range(n), 3))))
            elif choice == "ladder_gen":
                ops.append(("ladder", rng.randrange(n), False, rng.randint(2, 4)))
            else:
                ops.append(("ladder", rng.randrange(n), True, rng.randint(2, 3)))
    m = rng.randint(1, n)
    readouts = sorted(rng.sample(range(n), m))
    return n, aux_used, {"ops": ops, "readouts": readouts}

def main():
    rng = random.Random(20261207)
    n_circuits = 1000
    shots_per = 15
    total_shots = 0
    total_extra_rungs = 0
    total_dyadic_sa = 0
    per_qubit_diffs = 0
    nondiag_diffs = 0

    for ci in range(n_circuits):
        n, n_a, circ = gen_circuit(rng)
        ref_rec, ref_bm, ref_bs, ref_N0, ref_mn = run_shot(n, n_a, circ, rng, is_ref=True)
        ref_frames = eval_frames(ref_rec, ref_bm, ref_bs, ref_N0, ref_mn, rng)
        # Verify all 3 frames match on ref shot
        assert ref_frames[0] == ref_frames[1] == ref_frames[2], f"Frame mismatch on ref circuit {ci}"

        ref_pq = eval_frames(ref_rec, ref_bm, ref_bs, ref_N0, ref_mn, rng, per_qubit=True)[0]
        pq_diff_here = False
        for si in range(shots_per):
            total_shots += 1
            rec, bm, bs, N0, mn = run_shot(n, n_a, circ, rng, is_ref=False)
            total_extra_rungs += sum(1 for m, _, _, _ in rec if m[0] == "ladder" and m[2] > 0)
            frames = eval_frames(rec, bm, bs, N0, mn, rng)
            for fi in range(3):
                assert frames[fi] == ref_frames[0], f"Shot/frame mismatch on circ {ci} shot {si} frame {fi}!"
            if not pq_diff_here:
                pq = eval_frames(rec, bm, bs, N0, mn, rng, per_qubit=True)[0]
                if pq[0] != ref_pq[0] or [t[:4] for t in pq[1]] != [t[:4] for t in ref_pq[1]]:
                    pq_diff_here = True
        if pq_diff_here:
            per_qubit_diffs += 1

        # Planted non-diagonal error control on first 200 circuits
        if ci < 200:
            found = False
            for _ in range(10):
                rec_b, bm_b, bs_b, N0_b, mn_b = run_shot(n, n_a, circ, rng, is_ref=False, break_non_diag=True)
                try:
                    fb = eval_frames(rec_b, bm_b, bs_b, N0_b, mn_b, rng)[0]
                    if fb != ref_frames[0]:
                        found = True
                        break
                except AssertionError:
                    found = True
                    break
            if found:
                nondiag_diffs += 1

    print(f"PASSED: {n_circuits} random mixed circuits (T+CS+CCZ+RUS+dyadic+aux_meas), {total_shots} shots x 3 frames")
    print(f"  0 mismatches across ALL steps, ALL extra rungs ({total_extra_rungs} extra rungs tested), ALL 3 frames (V, greedy, adversarial random)!")
    print(f"  Planted control 1 (per-qubit activation instead of per-block on CS/CCZ): differed in {per_qubit_diffs}/{n_circuits} circuits")
    print(f"  Planted control 2 (non-diagonal H correction injected): differed in {nondiag_diffs}/200 circuits")

if __name__ == "__main__":
    main()
