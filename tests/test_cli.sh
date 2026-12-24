#!/bin/bash
# tests/test_cli.sh <pbc binary>      [review 2026-12-05]
# Command-line behaviour of build/pbc that the C++ suites cannot see (main.cpp): flag order
# (bug 5), the guards and messages of bugs 2, 3, 6, 8, 9.  Run by `make test_cli` (part of
# `make test`).  Works in build/test_dirs/test_cli/; prints "N/N tests passed".
#   PBC_CLI_HEAVY=1  also runs the end-to-end check of bug 7 (a worker-thread exception in
#                    lazy statevector mode: about 2 GB of memory for a second).
BIN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
FORK="$(cd "$(dirname "$0")/.." && pwd)"
W="$FORK/build/test_dirs/test_cli"
rm -rf "$W"; mkdir -p "$W"
run=0; ok=0
pass() { run=$((run+1)); ok=$((ok+1)); printf "  %-78s OK\n" "$1"; }
fail() { run=$((run+1)); printf "  %-78s FAIL: %s\n" "$1" "$2"; }
# check <name> <condition (0 = true)> <detail>
check() { if [ "$2" -eq 0 ]; then pass "$1"; else fail "$1" "$3"; fi; }
header() { printf 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[%s];\ncreg c[%s];\n' "$1" "$2"; }

echo "=== test_cli: command line of build/pbc (review of 2026-12-05) ==="

# two commuting T gates whose product is free: --free-groups merges them with one auxiliary
# measurement and a conditioned Clifford (exact P(1) = 1/4; test_review_fixes Group 2)
{ header 2 1; printf 'h q[0];\nh q[1];\nt q[0];\ncx q[1],q[0];\nt q[0];\ncx q[1],q[0];\nh q[0];\nmeasure q[0] -> c[0];\n'; } > "$W/aux.qasm"
# a small Trotter-like circuit on which the group pass has something to order
{ header 4 4
  for step in 1 2; do
    for q in 0 1 2 3; do printf 'h q[%s];\nt q[%s];\nh q[%s];\n' $q $q $q; done
    for q in 0 1 2; do printf 'cx q[%s],q[%s];\nt q[%s];\ncx q[%s],q[%s];\n' $q $((q+1)) $((q+1)) $q $((q+1)); done
  done
  for q in 0 1 2 3; do printf 'measure q[%s] -> c[%s];\n' $q $q; done; } > "$W/trot.qasm"

echo "Bug 5: the strongest group flag wins, whatever the order"
label() { "$BIN" --task1 "$W/" trot --dummy --shots 1 --seed 1 "$@" 2>&1 | grep -oE "^(Reordered two-sided \(--reorder\)|Two-sided \(--two-sided\)|Free groups \(--free-groups\)|Commuting merge \(--merge-commuting\))" | head -1; }
body() { "$BIN" --task1 "$W/" trot --dummy --shots 1 --seed 1 "$@" 2>&1 | grep -av -iE "time|per shot|seconds"; }
want_r="Reordered two-sided (--reorder)"; want_t="Two-sided (--two-sided)"; want_f="Free groups (--free-groups)"
for flags in "--reorder --two-sided" "--two-sided --reorder" "--reorder --free-groups" "--free-groups --reorder" \
             "--reorder --merge-commuting" "--merge-commuting --two-sided --reorder --free-groups"; do
  got=$(label $flags); [ "$got" = "$want_r" ]; check "$flags -> --reorder" $? "got '$got'"
done
for flags in "--two-sided --free-groups" "--free-groups --two-sided" "--two-sided --merge-commuting"; do
  got=$(label $flags); [ "$got" = "$want_t" ]; check "$flags -> --two-sided" $? "got '$got'"
done
for flags in "--free-groups --merge-commuting" "--merge-commuting --free-groups"; do
  got=$(label $flags); [ "$got" = "$want_f" ]; check "$flags -> --free-groups" $? "got '$got'"
done
[ "$(body --reorder --two-sided)" = "$(body --reorder)" ]; check "--reorder --two-sided: whole output = --reorder" $? "outputs differ"
[ "$(body --two-sided --reorder)" = "$(body --reorder)" ]; check "--two-sided --reorder: whole output = --reorder" $? "outputs differ"
[ "$(body --reorder)" != "$(body --two-sided)" ]; check "(the two flags do differ on this circuit)" $? "same output: the test circuit is too easy"

echo "Unsupported flags (--precompile, --h-gadget, --lc) are rejected"
for fl in "--precompile o1" "--h-gadget" "--lc"; do
  out=$("$BIN" --task1 "$W/" aux --shots 20 --seed 5 $fl 2>&1); rc=$?
  { [ $rc -eq 1 ] && echo "$out" | grep -q "is not supported on the public CLI" && ! echo "$out" | grep -q "Histogram"; }
  check "$fl refused cleanly (rc=1)" $? "rc=$rc: $out"
done
for mode in "" "--mbqc" "--legacy-string" "--o1"; do
  out=$("$BIN" --task1 "$W/" aux --shots 200 --seed 5 $mode --free-groups 2>&1); rc=$?
  { [ $rc -eq 0 ] && echo "$out" | grep -q "Histogram"; }; check "default/--mbqc/--legacy-string/--o1 [$mode] with --free-groups still run" $? "rc=$rc"
done

echo "Bug 3: Task 2 with the readout written to c[2]"
{ header 3 3; printf 'h q[0];\nt q[0];\nh q[0];\ncx q[0],q[2];\nh q[2];\nt q[2];\nh q[2];\nt q[1];\nmeasure q[2] -> c[2];\n'; } > "$W/ro2.qasm"
for mode in "" "--mbqc"; do for vq in 1 2; do
  out=$("$BIN" --task2 "$W/" ro2 --vq $vq --precision 0.1 --seed 7 $mode 2>&1); rc=$?
  { [ $rc -eq 0 ] && echo "$out" | grep -q "Estimated probability"; }; check "--task2 --vq $vq $mode" $? "rc=$rc: $(echo "$out" | tail -1)"
done; done

echo "Bug 6: counts and inputs validated"
errmsg() { "$BIN" "$@" 2>&1 >/dev/null | tail -1; }
out=$(errmsg --task1 "$W/" aux --shots 0); echo "$out" | grep -q "shots must be at least 1"; check "--shots 0 refused" $? "$out"
out=$(errmsg --task1 "$W/" aux --shots -5); echo "$out" | grep -q "shots must be at least 1"; check "--shots -5 refused" $? "$out"
for mode in "--vq 1" "--vq 1 --mbqc" "--cap 1000"; do
  out=$(errmsg --task2 "$W/" ro2 $mode --precision 1e-7 --seed 7); echo "$out" | grep -q "Hoeffding bound asks for"
  check "--task2 $mode --precision 1e-7: clear error, no allocation" $? "$out"
  out=$(errmsg --task2 "$W/" ro2 $mode --confidence 1.5 --seed 7); echo "$out" | grep -qE "confidence must (lie strictly between|lie in|be in)"
  check "--task2 $mode --confidence 1.5 refused" $? "$out"
  out=$(errmsg --task2 "$W/" ro2 $mode --precision 0 --seed 7); echo "$out" | grep -qE "precision must (be positive|lie in|be in)"
  check "--task2 $mode --precision 0 refused" $? "$out"
done

echo "Bug 8: CRLF file with comments and x / z / sdg / cz"
printf 'OPENQASM 2.0;\r\ninclude "qelib1.inc";\r\n// registers\r\nqreg q[2];\r\ncreg cq[2];  // classical\r\n\r\nh q[0];\r\nx q[1];\r\nt q[0];\r\ncz q[0],q[1];\r\nsdg q[1];\r\nz q[0];\r\nh q[0];\r\nmeasure q[0] -> cq[0];\r\nmeasure q[1] -> cq[1];\r\n' > "$W/crlf.qasm"
out=$("$BIN" --task1 "$W/" crlf --shots 400 --seed 3 2>&1); rc=$?
# q1 = |1> exactly (x, then phases only), so every outcome ends in 1; q0: H T (Z) H -> both values
{ [ $rc -eq 0 ] && echo "$out" | grep -qE "^ +01 : [0-9]+" && echo "$out" | grep -qE "^ +11 : [0-9]+" && ! echo "$out" | grep -qE "^ +[01]0 : "; }
check "accepted; q1 always read as 1" $? "rc=$rc: $(echo "$out" | tail -3 | tr '\n' ' ')"

echo "Help text and removed-flag checks"
usage=$("$BIN" --help 2>&1)
{ echo "$usage" | grep -q "Maximum additive probability error" && ! echo "$usage" | grep -q "relative error"; }; check "--precision described as an additive error" $? "usage text"
err=$("$BIN" --task1 "$W/" aux --shots 20 --seed 1 2>&1 >/dev/null); ! echo "$err" | grep -q "WARNING"
check "task1 without removed flags: no warning" $? "warned"
err=$("$BIN" --task2 "$W/" ro2 --vq 1 --precision 0.2 --seed 7 --h-gadget 2>&1 >/dev/null); rc=$?
{ [ $rc -eq 1 ] && echo "$err" | grep -q "is not supported on the public CLI"; }
check "--task2 --h-gadget refused cleanly" $? "rc=$rc: $err"
err=$("$BIN" --task2 "$W/" ro2 --vq 1 --precision 0.2 --seed 7 2>&1 >/dev/null); ! echo "$err" | grep -q "WARNING"
check "--task2 without --h-gadget: no warning" $? "warned"
err=$("$BIN" --task1 "$W/" trot --shots 20 --seed 1 2>&1 >/dev/null); [ -z "$err" ]
check "default pipeline: nothing on stderr" $? "$err"

echo "P1.1 / P1.2: --group-rank-cap; one compilation"
for k in 0 64 -3; do
  out=$(errmsg --task1 "$W/" trot --dummy --shots 1 --free-groups --group-rank-cap $k); echo "$out" | grep -q "group-rank-cap must be between 1 and 63"
  check "--group-rank-cap $k refused" $? "$out"
done
[ "$(body --free-groups --group-rank-cap 63)" = "$(body --free-groups)" ]; check "--group-rank-cap 63 = the default" $? "outputs differ"
[ "$(body --reorder --group-rank-cap 12)" = "$(body --reorder)" ]; check "--group-rank-cap 12 changes nothing on a 4-qubit circuit" $? "outputs differ"
out=$(errmsg --task2 "$W/" ro2 --vq 1 --precision 0.1 --seed 7 --group-rank-cap 20); echo "$out" | grep -q "group-rank-cap is a Task 1 option"
check "--group-rank-cap in Task 2 refused" $? "$out"
# a 14-qubit layer of commuting rotations of rank 14: one group only with a cap above 12
{ header 14 2
  for q in $(seq 0 13); do printf 'h q[%s];\n' $q; done
  for q in $(seq 0 13); do printf 't q[%s];\n' $q; done
  for q in $(seq 0 12); do printf 'cx q[%s],q[%s];\nt q[%s];\ncx q[%s],q[%s];\n' $q $((q+1)) $((q+1)) $q $((q+1)); done
  for q in 0 3 6 9 12; do printf 'h q[%s];\n' $q; done
  printf 'measure q[0] -> c[0];\nmeasure q[13] -> c[1];\n'; } > "$W/wide.qasm"
g12=$("$BIN" --task1 "$W/" wide --dummy --shots 1 --seed 1 --merge-commuting --group-rank-cap 12 2>&1 | grep -oE "[0-9]+ T-group\(s\)" | grep -oE "^[0-9]+")
g63=$("$BIN" --task1 "$W/" wide --dummy --shots 1 --seed 1 --merge-commuting 2>&1 | grep -oE "[0-9]+ T-group\(s\)" | grep -oE "^[0-9]+")
{ [ -n "$g12" ] && [ -n "$g63" ] && [ "$g63" -lt "$g12" ]; }; check "14-qubit layer: $g12 T-groups with --group-rank-cap 12, $g63 by default" $? "g12=$g12 g63=$g63"
rm -f "$W/MSI.qasm"; out=$("$BIN" --task1 "$W/" trot --dummy --shots 1 --seed 1 --reorder --nf-tree 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ -s "$W/MSI.qasm" ] && [ "$(echo "$out" | grep -c "^Reordered two-sided")" = "1" ]; }
check "group flag + --nf-tree: summary printed once, MSI file written" $? "rc=$rc"

if [ "${PBC_CLI_HEAVY:-0}" = "1" ]; then
  echo "Bug 7 (heavy): a worker-thread exception is reported, not std::terminate"
  { header 1 1; for i in $(seq 26); do printf 'h q[0];\nt q[0];\n'; done; printf 'h q[0];\nmeasure q[0] -> c[0];\n'; } > "$W/ht26.qasm"
  out=$("$BIN" --task1 "$W/" ht26 --shots 4 --sv-mode lazy --threads 2 --seed 3 2>&1); rc=$?
  { [ $rc -eq 1 ] && echo "$out" | grep -q "Error: statevector mode: more than"; }
  check "--sv-mode lazy --threads 2 beyond the limit: exit 1 with the message (was SIGABRT, 134)" $? "rc=$rc"
fi

echo "Readout-only m=1 (--readout-only-m1) flags and outputs"
out=$("$BIN" --task1 "$W/" aux --readout-only-m1 --shots 400 --seed 11 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"pipeline":"readout_only_m1"' && echo "$out" | grep -q '"readout_only_m1":{'; }
check "--readout-only-m1 on aux.qasm (m=1) emits JSON" $? "rc=$rc: $out"
out=$("$BIN" --task1 "$W/" trot --readout-only-m1 --shots 20 --seed 11 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"method":"skipped"' && echo "$out" | grep -q '"histogram":{'; }
check "--readout-only-m1 on trot.qasm (m=4) skips & falls back cleanly" $? "rc=$rc: $out"
out=$(errmsg --task1 "$W/" aux --ro-max-states 5000); echo "$out" | grep -q "requires --readout-only-m1"
check "--ro-max-states without --readout-only-m1 refused" $? "$out"
out=$(errmsg --task2 "$W/" ro2 --vq 1 --precision 0.2 --readout-only-m1); echo "$out" | grep -q "requires --cap"
check "--readout-only-m1 rejected with Task 2 --vq" $? "$out"
out=$(errmsg --task2 "$W/" ro2 --max-magic 1 --precision 0.2 --readout-only-m1); echo "$out" | grep -q "requires --cap"
check "--readout-only-m1 rejected with Task 2 --max-magic" $? "$out"
out=$(errmsg --task2 "$W/" aux --cap 1 --precision 0.2 --readout-only-m1 --hw-virt); echo "$out" | grep -q "cannot be combined"
check "--readout-only-m1 rejected with --hw-virt" $? "$out"
out=$(errmsg --task2 "$W/" aux --cap 1 --precision 0.2 --readout-only-m1 --over-cap 1); echo "$out" | grep -q "cannot be combined"
check "--readout-only-m1 rejected with --over-cap" $? "$out"
out=$(errmsg --task2 "$W/" aux --cap 1 --precision 0.2 --readout-only-m1 --observables "$W/aux.qasm"); echo "$out" | grep -q "cannot be combined"
check "--readout-only-m1 rejected with --observables" $? "$out"
out=$("$BIN" --task2 "$W/" aux --cap 1 --precision 0.05 --opt-sampling --readout-only-m1 --seed 11 --threads 1 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"task":"task2_cap"' && echo "$out" | grep -q '"readout_only_m1":{"used":true' && echo "$out" | grep -q '"exact_mean":true' && echo "$out" | grep -q '"samples":0'; }
check "--task2 --cap --readout-only-m1 on aux.qasm returns exact zero-shot mean" $? "rc=$rc: $out"
out=$("$BIN" --task2 examples/paper/mixed_synth.qasm --cap 2 --precision 0.05 --opt-sampling --readout-only-m1 --seed 42 --threads 1 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"readout_only_m1":{"used":true' && echo "$out" | grep -q '"method":"exact_fourier"' && echo "$out" | grep -q '"exact_mean":true' && echo "$out" | grep -q '"exact_mu_a_hex":"0"' && echo "$out" | grep -q '"exact_mu_b_hex":"-1"' && echo "$out" | grep -q '"exact_mu_exp2":3' && echo "$out" | grep -q '"samples":0'; }
check "--task2 --cap 2 --readout-only-m1 on mixed_synth.qasm returns exact (-sqrt2/8) with 0 shots" $? "rc=$rc: $out"
out=$("$BIN" --task2 examples/paper/mixed_synth.qasm --cap 2 --precision 0.05 --opt-sampling --readout-only-m1 --ro-force-sample --seed 42 --threads 1 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"readout_only_m1":{"used":true' && echo "$out" | grep -q '"method":"adapt_block2"' && echo "$out" | grep -q '"exact_mean":false' && echo "$out" | grep -q '"l1_norm":1.000000'; }
check "--task2 --cap 2 --readout-only-m1 --ro-force-sample on mixed_synth.qasm runs adapt_block2 (L1=1.000)" $? "rc=$rc: $out"
out=$(errmsg --task1 "$W/" aux --readout-only-m1 --ro-force-sample --shots 10); echo "$out" | grep -q "requires --task2 --cap --readout-only-m1"
check "--ro-force-sample rejected in Task 1" $? "$out"
out=$(errmsg --task2 "$W/" aux --cap 1 --precision 0.1 --ro-force-sample); echo "$out" | grep -q "requires --task2 --cap --readout-only-m1"
check "--ro-force-sample rejected without --readout-only-m1" $? "$out"

echo "Default Task 1 pipeline (--mbqc) and --legacy-string fallback"
out=$("$BIN" --task1 "$W/" aux --shots 20 --seed 7 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"pipeline":"mbqc"'; }
check "default --task1 emits pipeline=mbqc" $? "rc=$rc: $out"
out=$("$BIN" --task1 "$W/" aux --legacy-string --shots 20 --seed 7 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"pipeline":"string"'; }
check "--task1 --legacy-string emits pipeline=string" $? "rc=$rc: $out"
out=$("$BIN" --task1 "$W/" aux --reference-backend --shots 20 --seed 7 --json - 2>/dev/null); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q '"pipeline":"mbqc"'; }
check "--task1 --reference-backend works without explicit --mbqc" $? "rc=$rc: $out"
out=$(errmsg --task1 "$W/" aux --legacy-string --mbqc --shots 20); echo "$out" | grep -q "cannot be combined"
check "--task1 --legacy-string --mbqc refused" $? "$out"
out=$(errmsg --task1 "$W/" aux --legacy-string --reference-backend --shots 20); echo "$out" | grep -q "need default Task 1"
check "--task1 --legacy-string --reference-backend refused" $? "$out"

echo "Cost-guarded prepass portfolio (--prepass)"
for pm in auto off ssa resynth full; do
  out=$("$BIN" --task1 "$W/" trot --reorder --prepass "$pm" --shots 20 --seed 7 --json - 2>/dev/null); rc=$?
  { [ $rc -eq 0 ] && echo "$out" | grep -q '"histogram":{'; }
  check "--prepass $pm accepted on Task 1 --reorder" $? "rc=$rc"
done
out=$(errmsg --task1 "$W/" trot --reorder --prepass bogus --shots 20); echo "$out" | grep -q "must be auto, off, ssa, resynth, or full"
check "--prepass bogus refused cleanly" $? "$out"
out=$(errmsg --task2 "$W/" ro2 --vq 1 --precision 0.1 --prepass auto); echo "$out" | grep -q "prepass is a Task 1 option"
check "--prepass rejected in Task 2" $? "$out"

echo
echo "$ok/$run tests passed"
[ "$ok" -eq "$run" ]
