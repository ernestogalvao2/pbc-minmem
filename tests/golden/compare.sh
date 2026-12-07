#!/bin/bash
# Bit-identity check vs PBC_cpp_opt reference outputs (tests/golden/ref_opt, captured 2026-12-01;
# the 5 *_hg.txt refreshed 2026-12-02 after the --h-gadget output fix in both codes);
# a file in tests/golden/ref_fork/ overrides its namesake (fork-specific, see its README.md).
# usage: tests/golden/compare.sh        (from fork root; builds build/pbc first)
set -e
FORK=$(cd "$(dirname "$0")/../.." && pwd); cd "$FORK"
make -s pbc >/dev/null
OUT="$FORK/build/golden_out"
bash tests/golden/golden.sh "$FORK/build/pbc" "$OUT" >/dev/null
n=$(ls tests/golden/ref_opt/*.txt | wc -l | tr -d ' ')
bad=0
nf=0
for f in tests/golden/ref_opt/*.txt; do
  b=$(basename "$f")
  # a fork-specific reference overrides the PBC_cpp_opt one (see ref_fork/README.md)
  if [ -f "tests/golden/ref_fork/$b" ]; then f="tests/golden/ref_fork/$b"; nf=$((nf+1)); fi
  if ! cmp -s "$f" "$OUT/$b"; then echo "DIFF: $b"; bad=$((bad+1)); fi
done
echo "golden: $((n-bad))/$n identical ($nf from ref_fork/)"
[ $bad -eq 0 ]
