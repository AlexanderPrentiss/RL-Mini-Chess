# RL-Mini-Chess

Run value-only Monte Carlo tree search (UCT) on Gardner’s 5×5 chess and evaluate moves with Fairy-Stockfish.

## Reproduce the smoke test

Run these commands from the project root. The tested host was x86-64 Linux on an AMD Ryzen AI 9 HX 370, with CPython 3.14.10 and g++ 15.2.0. The package declares Python 3.11+ support. The original rules and search smoke test used 3.14.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' numpy==2.5.5 pytest==9.2.0
```

Build the tested engine revision locally with Git, GNU Make and a C++17 compiler.

```bash
git clone https://github.com/fairy-stockfish/Fairy-Stockfish.git .local-engine
git -C .local-engine checkout --detach 4779441312a5ddfbee5e340ce46a6b95d23cd421
make -C .local-engine/src -j4 build ARCH=x86-64-modern
export FAIRY_STOCKFISH_PATH="$PWD/.local-engine/src/stockfish"
gardner-smoke --config configs/smoke.toml
gardner-smoke --config configs/smoke.toml --simulations 16 --seed 7
pytest -q
```

On the existing checkout, activate the venv and export the path to reuse the compiled binary. The CLI also accepts `--engine` and `--nodes`. Each invocation prints one JSON record suitable for redirection. The optional simulation count adds a material-guided decision and a separate, root-restricted engine judgment of the chosen action.

## Watch self-play

With the project environment active, run the terminal viewer from the repository root.

```bash
python -m neural_mcts.watch
```

The board updates after each move, with White at the bottom. Both sides use material-guided MCTS. The viewer uses Pyffish for the rules and runs independently of the reference engine. Use `--delay` to change the pause in seconds, `--simulations` to change the search budget per turn, and `--seed` to replay a game. Press Ctrl+C to stop.

## Results

The starting position had seven legal moves. Pyffish and Fairy-Stockfish agreed on all seven, and the engine honored each root-move restriction.

| Opening-position smoke test | Selected move | Engine score for White |
| --- | --- | --- |
| Fairy-Stockfish, 256 nodes | `a2a3` | +14 cp |
| Material UCT, 16 simulations, seed 7 | `b1a3` | −440 cp in a separate 256-node search restricted to that move |

On a mate-in-one fixture, material UCT selected a mating move with 256 simulations and seed 3. The initial M2 suite passed all 28 checks with the live engine. With the binary unavailable, 23 checks passed and the five live checks skipped.

## Reproduce the bounded value-network pilot

The research run used CPython 3.12.14, PyTorch 2.14.0, Pyffish 0.0.91, NumPy 2.5.3, pandas 3.0.6, PyArrow 25.0.1 and Matplotlib 3.11.2. Activate an environment with these packages, install the project with `python -m pip install -e '.[dev,research]'`, and export the reference-engine path as above. The measured search trials used one CPU thread pinned to logical CPU 0 on Linux. Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cfg=configs/pilot.toml
data=data/pilot-reproduction
models=artifacts/pilot-reproduction
run=results/pilot-reproduction

python -m neural_mcts.data.pilot --config "$cfg" --out "$data"
python scripts/inspect_dataset.py --data "$data"
python scripts/train_value.py --config "$cfg" --data "$data" --out "$models"
python experiments/prepare_reference.py --config "$cfg" --data "$data" --out "$data/reference"
for experiment in capacity_vs_accuracy accuracy_vs_search quality_vs_compute; do
  taskset -c 0 python "experiments/$experiment.py" --config "$cfg" --data "$data" --models "$models" --out "$run" || break
done
python scripts/check_pilot.py --data "$data" --run "$run"
python analysis/plot_pilot.py --run "$run" --reference "$data/reference/reference.json" --out "$run/analysis"
```

Add `--smoke` to the data command in a separate directory for a 56-label integration check. Labeling resumes from its journal. Training requires a new output directory per width and seed. Reference preparation reuses a compatible cache. Each experiment resumes its own CSV after checking the run manifest. Plotting reads only saved measurements. The same commands accept a different config and fresh paths for an owner-approved larger run. The proposed larger config is `configs/proposed_final.toml`.

The pilot trained widths 16 and 64 on 800 positions. Their validation-selected checkpoints achieved test MSEs of 0.533 and 0.447 on 100 positions. Across ten White-to-move benchmark roots, both crossed a development-selected mean-regret threshold of 0.60 at 16 simulations. Material crossed at 32, and rollout remained above threshold on the tested grid. The untrained width-16 checkpoint also crossed at 16. The ten-position comparison leaves the effect of learning on search efficiency unresolved.
