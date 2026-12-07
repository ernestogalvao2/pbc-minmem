#!/bin/bash
# usage: golden.sh <pbc binary> <outdir>   — fixed-seed runs across modes; strips timing lines
BIN=$1; OUT=$2; FORK=$(cd "$(dirname "$0")/../.." && pwd)
rm -rf $OUT; mkdir -p $OUT/work
T1="circuits/ToyExample1/Toy1-input circuits/ToyExample2/Toy2-input circuits/ToyExample3/Toffoli0 circuits/ToyExample3/Toffoli3"
for f in $FORK/tests/new_circuits/*.qasm; do b=$(basename $f .qasm); case $b in MSI*|hybrid_*) ;; *) T1="$T1 tests/new_circuits/$b";; esac; done
T2="circuits/ToyExample2/Toy2-input-hybrid circuits/ToyExample3/Toffoli0-hybrid tests/new_circuits/hybrid_2q tests/new_circuits/hybrid_3q"
strip() { grep -av -iE "time|Circuit: |per shot|seconds" "$1"; }
run() { # case-name circuitpath args...
  local name=$1 c=$2; shift 2; local d=$OUT/work/$name/; mkdir -p $d; cp $FORK/$c.qasm $d
  local task=$1; shift; $BIN $task $d $(basename $c) "$@" > $d/stdout.txt 2>&1; echo "exit=$?" >> $d/stdout.txt
  for f in $(cd $d && find . -type f ! -name "$(basename $c).qasm" | sort); do echo "=== $f"; strip $d/$f; done > $OUT/$name.txt
}
for c in $T1; do n=$(basename $c)
  for mode in "" "--mbqc"; do for sim in "" "--dummy"; do for g in -1 1; do
    tag="${n}_t1${mode}${sim}_g$g"; run "$tag" $c --task1 --shots 200 --paths 20 --seed 7 --greedy-order $g $mode $sim
  done; done; done
  run "${n}_o1" $c --task1 --shots 200 --paths 20 --seed 7 --o1 --dummy
  run "${n}_pc1" $c --task1 --shots 200 --paths 20 --seed 7 --precompile o1
  run "${n}_hg" $c --task1 --shots 200 --paths 20 --seed 7 --h-gadget
done
for c in $T2; do n=$(basename $c); for vq in 1 2; do for mode in "" "--mbqc"; do
  run "${n}_t2_vq${vq}${mode}" $c --task2 --vq $vq --precision 0.1 --seed 7 $mode
done; done; done
ls $OUT/*.txt | wc -l
