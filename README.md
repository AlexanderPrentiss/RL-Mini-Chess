# RL-Mini-Chess

Run value-only Monte Carlo tree search (UCT) on Gardner’s 5×5 chess and evaluate moves with Fairy-Stockfish.

## Reproduce the smoke test

Run these commands from the project root. The tested host was x86-64 Linux on an AMD Ryzen AI 9 HX 370, with CPython 3.14.10 and g++ 15.2.0. The package declares Python 3.11+ support. Only 3.14.10 was exercised.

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

On a mate-in-one fixture, material UCT selected a mating move with 256 simulations and seed 3. The test suite passed all 28 checks with the live engine. With the binary unavailable, 23 checks passed and the five live checks skipped.
