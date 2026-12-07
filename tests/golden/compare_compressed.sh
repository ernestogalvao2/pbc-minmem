#!/bin/bash
# usage: tests/golden/compare_compressed.sh <fork root> <scratch outdir>   [#2, 2026-12-02]
# Golden statevector runs (task 1, string + mbqc, greedy -1/1) with --sv-mode compressed,
# compared with the eager reference outputs after dropping the extra "compressed" lines.
FORK=$1; OUT=$2; BIN=$FORK/build/pbc
rm -rf $OUT; mkdir -p $OUT/work
T1="circuits/ToyExample1/Toy1-input circuits/ToyExample2/Toy2-input circuits/ToyExample3/Toffoli0 circuits/ToyExample3/Toffoli3"
for f in $FORK/tests/new_circuits/*.qasm; do b=$(basename $f .qasm); case $b in MSI*|hybrid_*) ;; *) T1="$T1 tests/new_circuits/$b";; esac; done
strip() { grep -av -iE "time|Circuit: |per shot|seconds|compressed" "$1"; }
run() { local name=$1 c=$2; shift 2; local d=$OUT/work/$name/; mkdir -p $d; cp $FORK/$c.qasm $d
  local task=$1; shift; $BIN $task $d $(basename $c) "$@" > $d/stdout.txt 2>&1; echo "exit=$?" >> $d/stdout.txt
  for f in $(cd $d && find . -type f ! -name "$(basename $c).qasm" | sort); do echo "=== $f"; strip $d/$f; done > $OUT/$name.txt; }
n=0; bad=0
for c in $T1; do nm=$(basename $c)
  for mode in "" "--mbqc"; do for g in -1 1; do
    tag="${nm}_t1${mode}_g$g"
    run "$tag" $c --task1 --shots 200 --paths 20 --seed 7 --greedy-order $g $mode --sv-mode compressed
    n=$((n+1)); if ! cmp -s <(grep -av -i compressed $FORK/tests/golden/ref_opt/$tag.txt) $OUT/$tag.txt; then echo "DIFF $tag"; bad=$((bad+1)); fi
  done; done
done
echo "compressed vs eager golden: $((n-bad))/$n identical"
