#!/bin/bash
set -eu
renice 15 -p $$ >/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cfg=configs/m7.toml
data=data/m7
models=artifacts/m7
run=results/m7
GARDNER_WORKERS=4 python -m neural_mcts.data.pilot --config "$cfg" --out "$data"
python scripts/inspect_dataset.py --data "$data"
GARDNER_WORKERS=4 python experiments/prepare_reference.py --config "$cfg" --data "$data" --out "$data/reference"
python scripts/train_value.py --config "$cfg" --data "$data" --out "$models"
export PYTHONPATH="$PWD/artifacts/binding"
for experiment in capacity_vs_accuracy accuracy_vs_search quality_vs_compute; do
  taskset -c 2 python "experiments/$experiment.py" --config "$cfg" --data "$data" --models "$models" --out "$run"
done
python scripts/check_pilot.py --data "$data" --run "$run"
python analysis/plot_pilot.py --run "$run" --reference "$data/reference/reference.json" --out "$run/analysis"
python scripts/audit_m7.py
