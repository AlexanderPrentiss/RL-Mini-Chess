#!/usr/bin/env bash
# Use an empty directory to measure uncached work. Each launch includes startup.
set -eu
renice 15 -p $$ >/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=${1:-data/scaling}
mkdir "$out"
sed -e 's/train = 1000/train = 180/' -e 's/= 100$/= 20/' -e 's/= 10$/= 2/' -e 's/quality_count = 36/quality_count = 6/' configs/desktop.toml > "$out/sample.toml"
for n in 1 2 4; do
  GARDNER_WORKERS=$n /usr/bin/time -f %e -o "$out/$n.time" python -m neural_mcts.data.pilot --config "$out/sample.toml" --out "$out/w$n"
  python scripts/inspect_dataset.py --data "$out/w$n"
  cmp "$out/w1/positions.jsonl" "$out/w$n/positions.jsonl"
  cmp <(grep logical_label_id "$out/w1/diagnostics.json") <(grep logical_label_id "$out/w$n/diagnostics.json")
done
