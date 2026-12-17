#!/usr/bin/env bash
# Fixed-work replication only. Never aggregate concurrent wall times as isolated latency.
set -eu
renice 15 -p $$ >/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in 0 1; do
  GARDNER_SHARD=$i/2 python experiments/accuracy_vs_search.py --config configs/desktop.toml --data data/w1 --models artifacts/desktop --out results/replicate &
  pids[$i]=$!
done
wait "${pids[0]}"
wait "${pids[1]}"
