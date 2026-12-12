# RL-Mini-Chess

This MATH 539 project studies how learned value accuracy changes the search computation needed to choose strong moves in Gardner’s 5×5 chess. The first implementation pass covers M0–M2 of the [research plan](NEURAL_MCTS_PROJECT_PLAN.md). It provides game rules, a reference-engine adapter and two classical UCT baselines.

## Reproduce the smoke test

Run these commands from the project root. The tested host was x86-64 Linux on an AMD Ryzen AI 9 HX 370, with CPython 3.14.10 and g++ 15.2.0. The package declares Python 3.11+ support. Only 3.14.10 was exercised.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' numpy==2.5.5 pytest==9.2.0
```

Build the tested engine revision locally with Git, GNU Make and a C++17 compiler. The initial inspection found neither the rules binding nor an installed engine executable. The first sandboxed pip and Git attempts failed to reach the package hosts. Network-enabled installation and compilation succeeded.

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

## Milestone checks

| Milestone | Command or check | Observed result |
| --- | --- | --- |
| M0 | `gardner-smoke --config configs/smoke.toml` | Both engines identified `gardner` and the starting FEN below. The unrestricted UCI run chose `a2a3`, +14 cp from White’s perspective, at 256 requested and reported nodes. |
| M1 | `pytest -q tests/test_game.py tests/test_engine.py` | All 17 checks at the milestone gate passed. Fixtures cover immutable legal transitions, illegal moves, encoding, mate, stalemate, insufficient material, the halfmove rule and threefold repetition. |
| M1 live integration | Opening and successor depth-one perft, mate/stalemate perft, restricted search and repeated evaluation | Engine and binding move sets agreed. All seven opening restrictions were honored. White-to-move and Black-to-move mates in one each scored +mate at the root and −1 at the child. A repeated cold-hash search returned the same score, move and node count. |
| M2 synthetic | `pytest -q tests/test_mcts.py` | Wrote the two-ply tests first. Their initial collection failed because the search module did not yet exist. All three initial checks passed before Gardner search tests. Subsequent checks cover adversarial replies and rollout parity. |
| M2 Gardner | `pytest -q tests/test_evaluation.py` | Material UCT chose mate in one at 256 simulations (seed 3). Seeded rollout trials reproduced visits, values and truncation counts. |
| Integrated smoke | `gardner-smoke --config configs/smoke.toml --simulations 16 --seed 7` | Material UCT chose `b1a3` after 16 expansions and 16 evaluator calls. The 256-node restricted judge scored it −440 cp. This single position exercises the interfaces. |
| Final suite with binary | `pytest -q` | 28 passed, including failure-path tests for timeouts, premature exit and incompatible handshakes. |
| Final suite without discoverable binary | `env -u FAIRY_STOCKFISH_PATH pytest -q -rs` | 23 passed, 5 explicitly skipped on this host. An explicitly configured invalid engine path fails the live checks. |

The official start position returned by `pyffish.start_fen("gardner")` is `rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1`. Its legal moves are `a2a3 b2b3 c2c3 d2d3 e2e3 b1a3 b1c3`. Direct UCI probes at the terminal fixtures returned `bestmove (none)` with `mate 0` at checkmate and `cp 0` at stalemate.

## Implementation decisions

- **Rules and history.** The frozen `GameState` in `src/neural_mcts/game/state.py` stores a validated initial FEN and an immutable tuple of legal moves. Pass a custom initial FEN for fixtures, then call `apply_move` to replay history. Calls to Pyffish use the variant, initial FEN and full move list. Empty move lists use `game_result`. Positions with moves also check immediate and optional game ends and insufficient material for both players. The project claims available draws immediately. A game created from a midgame FEN has history only from that point forward.
- **Encoding.** `game/encoding.py` emits float32 planes in `PNBRQKpnbrqk` order, followed by a plane of ones for White to move or zeros for Black. Each plane runs from a5 at the upper left to e1 at the lower right. Flattening in C order yields 325 features. Repetition history and clocks are retained for rules but omitted from the network input.
- **Reference scores.** `game/engine.py` uses one persistent UCI subprocess per context. Each query issues `ucinewgame` (clears the transposition table in the pinned build), waits for `readyok`, restores the full history and searches at a positive node limit. The smoke config uses one thread, 16 MiB hash, classical evaluation with NNUE disabled and a 10-second response deadline. The adapter preserves reported nodes, raw score, mate distance or cp, any UCI bound and best move. Exceptions identify invalid input, missing executable, timeouts, bad replies and process failures. A protocol failure retires the worker.
- **Perspective.** Every evaluator scores the side to move. Exact terminal outcomes bypass the evaluator. For engine scores, `tanh(cp / 400)` gives a bounded utility and signed mate gives ±1. UCI mate zero means the root player is mated. A restricted root search scores the root player directly. Converting a child utility to a parent action utility negates it.
- **UCT.** `search/mcts.py` uses structural state and evaluator contracts from `evaluation/base.py`. Each call starts a fresh tree. One simulation expands at most one unvisited action. Once all children are visited, selection maximizes the negative child mean plus the UCT exploration term (default constant √2). Backup flips sign at every ply. Moves are sorted, then shuffled with a local seeded generator. Equal UCT scores and equal final visit counts favor earlier expansion order. Unvisited root moves have zero visits and a null estimate. Expansion counts exclude the root.
- **Evaluators.** Material uses pawn 1, knight/bishop 3, rook 5 and queen 9, excludes kings, and returns `tanh(side_to_move_balance / 10)`. Rollouts sample uniformly from sorted legal moves with a separate seeded generator. The default cap is 80 plies. A terminal reached on the final allowed ply counts as a genuine outcome. Ongoing games at the cap receive zero and increment `truncations`. Use a fresh rollout evaluator per trial and read `truncations / calls` when calls are positive.
- **Timing.** Pass exactly one of `simulations` or `seconds` to `search`. The end-to-end timer uses `perf_counter` from RNG and tree construction through final action selection. It includes per-node game operations and leaf evaluation. The evaluator timer surrounds only nonterminal evaluator calls. Check the deadline between simulations and complete the last simulation. Results include actual elapsed time, overshoot, completed simulations and separate terminal/evaluator counts. At zero completed simulations the first seeded legal move is returned. For future timed comparisons prepare equivalent root states, since game objects cache derived rule results.

## Environment, deviations and remaining work

The Pyffish wheel was 0.0.91 (internal ID `Fairy-Stockfish 121126 LB`). The separately built UCI engine reported `Fairy-Stockfish 121226`. Record the source revision above as well as the build ID when reproducing scores. The tested environment used NumPy 2.5.5, pytest 9.2.0, pluggy 1.7.0, iniconfig 2.3.1, packaging 26.4 and Pygments 2.21.0. `python -m pip check` passed.

The smoke config uses standard-library TOML. UCT and its node type share one module, and encoding checks live with the game tests. PyTorch, pandas, PyArrow, PyYAML and matplotlib are declared under the optional `research` extra for later milestones. The M0–M2 runtime uses only Pyffish, NumPy and the Python standard library. Generated data, research outputs, local engines and the virtual environment are ignored by Git.

M3 is next: a tiny reachable-position dataset, restartable labels, game-level splits, cross-split encoding deduplication and a measured labeling-throughput pilot. M4 adds training and checkpoints, M5 the independent reference benchmark, and M6 the reproducible analysis. M7 requires pilot-based cost estimates and an explicit launch decision. Dataset generation, training and full benchmarks have not run. Label throughput, final node budgets, GPU behavior and any relationship between model capacity and search efficiency remain unmeasured.
