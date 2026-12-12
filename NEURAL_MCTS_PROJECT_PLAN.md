# Neural-Guided MCTS: How Learning Substitutes for Exploration

**Course:** MATH 539 — Mathematics for Machine Learning  
**Project:** Controlled experimental investigation of value-guided Monte Carlo Tree Search (MCTS)  
**Environment:** Gardner's 5×5 mini-chess  
**Implementation:** Python, PyTorch, Pyffish, Fairy-Stockfish

## 1. Instructions for Codex

Act as an implementation collaborator on a research repository, not as a developer building a chess-playing product. The primary deliverable is a reproducible experimental pipeline that supports a mathematical investigation of the relationship between learned value approximation and search computation.

- Inspect the existing repository, environment, dependencies, and any existing implementation before making changes. Preserve existing work; do not overwrite unrelated files.
- Implement in the milestone order below. Keep each component independently testable and avoid speculative abstractions or unnecessary infrastructure.
- First establish that the selected mini-chess variant and engine interfaces actually work in this environment. Do not assume that installed versions expose the same API or variant identifiers as examples online.
- Use small smoke-test datasets and search budgets during development. Do not automatically launch full dataset generation, expensive training sweeps, or long-running benchmarks. Provide commands for those jobs and estimate their cost from pilot measurements.
- Run relevant tests after each milestone. Document failed checks, unresolved dependencies, assumptions, and any deviations from this specification. Never invent experimental results.
- Keep configurations, run metadata, seeds, raw measurements, and plotting code sufficient for reproducibility. Prefer simple, readable implementations over elaborate frameworks.
- Use type hints, small functions, descriptive names, and docstrings for public interfaces. Explicitly document value perspective, termination semantics, tensor shapes, and timing boundaries.
- Do not implement policy learning, PUCT, a web UI, distributed training, or a custom chess engine in the initial scope.
- At the end of the first implementation pass, report files created/changed, checks executed, results of those checks, commands to reproduce the smoke test, and remaining milestones. If a dependency is unavailable, isolate it behind an interface and report the actual blocker rather than fabricating a successful integration.

## 2. Research objective

Investigate whether increasing the capacity and accuracy of a learned value function reduces the number of MCTS simulations needed to select strong actions, and whether the resulting reduction in search computation offsets the increased neural inference cost.

The project is not primarily about maximizing playing strength. It should answer three research questions:

1. **Capacity → accuracy:** How does neural network parameter count affect held-out value approximation error?
2. **Accuracy → search efficiency:** How does approximation accuracy affect decision quality at a fixed MCTS simulation budget?
3. **Computational cost → decision quality:** Does a more expensive evaluator yield better decisions at a fixed wall-clock budget?

A fourth analysis will investigate whether the effect of approximation error depends on the reference action-value gap.

### Scope changes from the original proposal

- Replace standard chess with Gardner's mini-chess to reduce computational load.
- Use supervised distillation of reference-engine evaluations for the initial value networks, rather than full self-play reinforcement learning. MCTS remains a planning algorithm; this training pipeline is supervised learning, not end-to-end RL.
- Restrict the search to value-only UCT. Keep action priors uniform/absent and hold the selection rule fixed across evaluators.
- Use one MLP architecture family with systematically varying width to isolate capacity. CNNs and learned policies are optional future extensions, not prerequisites.

## 3. External dependencies and engine integration

### Game rules: Pyffish

- Repository: https://github.com/fairy-stockfish/Fairy-Stockfish
- Python package: https://pypi.org/project/pyffish/

Use Pyffish for legal moves, FEN handling, game-state transitions, and terminal detection. Verify that the installed package supports the Gardner variant (expected identifier: `gardner`) and inspect its actual callable signatures.

Obtain the official starting FEN from the library/variant definition rather than hardcoding an assumed starting layout. Preserve sufficient move history for repetition and draw adjudication. Do not assume an empty legal-move list alone detects all terminal states.

### Reference evaluator: Fairy-Stockfish

- Repository: https://github.com/fairy-stockfish/Fairy-Stockfish
- Use a local Fairy-Stockfish executable via UCI, configurable through `FAIRY_STOCKFISH_PATH` or a CLI/config option.
- Prefer a persistent engine subprocess per worker. Avoid spawning a fresh process per position.
- Confirm `UCI_Variant`, the actual variant identifier, supported options, and node-limited search using a real UCI handshake.
- Set the same variant/rules as Pyffish. Use one engine thread per labeling worker and a documented hash size. Record engine version/build and network settings if applicable.
- For reproducible reference evaluation, document hash-clearing/new-game policy, search settings, node limits, and score perspective. Validate whether root-restricted `searchmoves` is supported. If not, evaluate successor positions with the correct sign and document the difference in protocol.
- Parse both centipawn and mate scores. Report timeout, malformed-response, and process failures explicitly. Implement clean process shutdown.

Illustrative UCI session (verify against the actual installed build):

```text
uci
setoption name UCI_Variant value gardner
setoption name Threads value 1
isready
position startpos
go nodes 10000
```

Use `position fen ... moves ...` as appropriate when preserving history. Confirm engine/Pyffish legal moves and terminal semantics agree. The engine serves as teacher and benchmark judge; it must not be called inside the learned MCTS search path.

### Python dependencies

Start with Python 3.11+ (subject to installed Pyffish compatibility), PyTorch, NumPy, pandas, PyArrow, PyYAML, matplotlib, pytest, and Pyffish. Add other libraries only if needed. Keep dependency and installation instructions in `pyproject.toml` and `README.md`.

Training should support CPU and CUDA. The available local training GPU is an RTX 3090, but CPU is the primary search-inference benchmark initially. CPU-side engine labeling and game transitions may dominate runtime; verify with profiling rather than assuming GPU compute is the bottleneck.

## 4. Repository layout

Adapt to existing project conventions if necessary, but preserve the separation between reusable source, orchestration, experiments, data, and analysis. Create directories as needed rather than filling the repository with unused placeholder implementations.

```text
neural-mcts/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── dataset.yaml
│   ├── training.yaml
│   ├── benchmark.yaml
│   └── models/
│       ├── tiny.yaml
│       ├── small.yaml
│       ├── medium.yaml
│       └── large.yaml
├── src/neural_mcts/
│   ├── game/
│   │   ├── state.py
│   │   ├── encoding.py
│   │   └── engine.py
│   ├── data/
│   │   ├── generation.py
│   │   ├── labeling.py
│   │   └── dataset.py
│   ├── models/
│   │   └── value.py
│   ├── search/
│   │   ├── node.py
│   │   ├── uct.py
│   │   └── mcts.py
│   ├── evaluation/
│   │   ├── base.py
│   │   ├── material.py
│   │   ├── rollout.py
│   │   ├── neural.py
│   │   └── reference.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── losses.py
│   └── metrics.py
├── scripts/
│   ├── generate_positions.py
│   ├── label_positions.py
│   ├── prepare_dataset.py
│   ├── train_value.py
│   └── train_all.py
├── experiments/
│   ├── capacity_vs_accuracy.py
│   ├── accuracy_vs_search.py
│   └── quality_vs_compute.py
├── analysis/
│   ├── plot_training.py
│   ├── plot_value_accuracy.py
│   ├── plot_search_efficiency.py
│   ├── plot_compute_efficiency.py
│   └── notebooks/
├── tests/
│   ├── test_game.py
│   ├── test_encoding.py
│   ├── test_engine.py
│   ├── test_dataset.py
│   ├── test_mcts.py
│   ├── test_evaluation.py
│   └── test_models.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── benchmarks/
├── artifacts/
│   └── checkpoints/
├── results/
│   ├── training/
│   ├── experiments/
│   └── figures/
└── report/
```

Commit source, configs, tests, documentation, and small fixtures. Git-ignore bulk datasets, checkpoints, generated run outputs, caches, virtual environments, and local binaries. Figure generators must read saved measurements, not rerun experiments. No database or experiment-tracking service is necessary initially.

## 5. Game state and conventions

Create a lightweight, immutable or safely copyable `GameState` abstraction around Pyffish. MCTS must not depend directly on Pyffish, PyTorch, or UCI.

Suggested interface:

```python
class GameState:
    def legal_moves(self) -> list[str]: ...
    def apply_move(self, move: str) -> "GameState": ...
    def is_terminal(self) -> bool: ...
    def terminal_value(self) -> float: ...
    def encode(self) -> np.ndarray: ...
```

`terminal_value()` should raise an error for nonterminal states and return the outcome from the perspective of the player to move for terminal states.

### Global value convention

Every state evaluator returns a scalar in `[-1, 1]`, from the perspective of the player to move in that state:

- `+1`: winning terminal outcome or maximally favorable evaluation
- `0`: draw or neutral evaluation
- `-1`: losing terminal outcome or maximally unfavorable evaluation

This is a normalized engine-derived utility for nonterminal training targets, **not a calibrated probability of winning**. Alternating players implies a sign change when converting values between successive plies. Reference action scores must be expressed from the root player's perspective.

### Board encoding

Use a fixed 5×5 board orientation and 13 input planes:

- 6 binary planes for White's piece types.
- 6 binary planes for Black's piece types.
- 1 constant binary plane for the side to move.

Shape: `(13, 5, 5)`, flattened to 325 features for the MLP. Document plane order and square orientation, and verify parsing of the actual variant FEN. Use the same encoding for training and inference.

Retain history and rule state in `GameState` even when the network cannot observe it. Handle exact terminal values before calling the network. The initial 13-plane representation intentionally omits nonterminal history-dependent draw information; acknowledge this limitation in the report. If adding extra features later, version the encoding and regenerate all comparable checkpoints.

## 6. Dataset generation and preparation

### Data source

Generate reachable mini-chess positions locally. Do not crop 8×8 chess positions into 5×5 boards. Use a mixture of:

- Uniformly random legal play (diversity).
- Weak engine play with randomized exploration.
- Stronger engine play with occasional randomized legal moves (more strategic positions).

Make mixture proportions, engine generation budget, exploration probability, maximum game length, sampling stride, and seed configurable. A reasonable pilot is an approximately even mixture; adjust only based on measured diversity and generation cost, then freeze the final dataset configuration.

Sample across early, middle, and late game positions. Keep the generating policy and game ID with each sample. If generation reaches an administrative ply cap, stop the trajectory without falsely labeling it a true draw.

### Label generation

For each nonterminal position, evaluate with a fixed reference engine budget (pilot: 1,000–10,000 nodes; tune using throughput and label quality). Use:

$$y(s)=\tanh\left(\frac{\operatorname{CP}_{\mathrm{stm}}(s)}{\tau}\right),\qquad \tau=400$$

Here `CP_stm` is a centipawn score converted to the side-to-move perspective if necessary. Treat `tau=400` as a configurable normalization scale, not a calibrated chess constant. Keep it fixed across comparable runs.

- Terminal wins/losses/draws receive exact labels `+1/-1/0` according to perspective.
- Engine-reported mate scores receive `+1` or `-1` based on the mating side, separately from centipawn scores. Record mate distance and raw score for diagnostics.
- Store raw scores, score type, and normalized targets to allow future reprocessing without rerunning the engine.
- Labeling must be restartable, with incremental outputs and stable IDs. Avoid repeated engine evaluation of identical state/history records where safely possible.

### Suggested data schema

Each position record should include at least:

```text
position_id, game_id, variant, fen, initial_fen, move_history,
ply, side_to_move, generation_policy, generation_seed,
is_terminal, terminal_value, score_type, raw_cp, mate_distance,
value_target, label_nodes_requested, label_nodes_actual,
engine_version, split
```

Keep dataset-level metadata (normalization scale, engine settings, configs, source run ID, schema version) in a manifest. Use JSONL for raw trajectories/positions, Parquet for labeled tabular data, and optionally NumPy arrays for encoded inputs. Avoid duplicating large encoded datasets if on-demand encoding is fast enough.

### Splits and initial sizes

| Split / stage | Target |
|---|---:|
| Debug dataset | 1,000 positions |
| Pilot dataset | 10,000 positions |
| Full training | 100,000 positions |
| Validation | 10,000 positions |
| Value test | 10,000 positions |
| Independent MCTS benchmark | 500 nonterminal positions |

These are initial targets, not mandatory counts. Benchmark throughput before scaling. Use even smaller datasets (e.g. 50–100 positions) for automated smoke tests.

Prevent leakage: assign whole games to splits before sampling, then remove overlapping position/encoding keys across splits, including the independent MCTS benchmark. Store split assignments permanently. Where history differs but encoded input is identical, keep examples in the same split or drop cross-split duplicates. Record final counts and class/target distributions. Do not select models or hyperparameters using the test or MCTS benchmark sets.

## 7. Value network family and training

Implement one configurable MLP with two hidden layers:

$$325\rightarrow H\rightarrow H\rightarrow 1$$

Use ReLU hidden activations and a final tanh. Flatten the board input, preserve a consistent batch dimension, and return one scalar per sample.

| Model | Hidden width H | Trainable parameters |
|---|---:|---:|
| Tiny | 16 | 5,505 |
| Small | 64 | 25,089 |
| Medium | 256 | 149,505 |
| Large | 1024 | 1,384,449 |

Parameter formula including biases: `H**2 + 328*H + 1`. Confirm counts programmatically.

Use mean squared error:

$$\mathcal L(\theta)=\frac1N\sum_{i=1}^N\big(V_\theta(s_i)-y_i\big)^2.$$

Start with AdamW, a configurable learning rate (e.g. `1e-3`), batch size (e.g. `256`), and up to 50 epochs. These are pilot defaults, not optimized hyperparameters. Keep training data, encoding, loss, optimizer family, and primary training protocol consistent across widths. If tuning is necessary, use validation only and document the budget/protocol.

Save checkpoints at epochs `1, 5, 10, 25, 50` when reached, plus the best validation checkpoint. Save an untrained initialization checkpoint if useful. Checkpoints at different epochs provide additional accuracy levels without changing architecture.

Use at least three independent training seeds for final experiments if time permits. Record resolved config, seed, dataset identifier/hash, model width, actual parameter count, epoch, loss curves, training duration, and checkpoint path. Save model state dictionaries and metadata, not pickled model objects. Support deterministic seeding where feasible and document nondeterminism.

For held-out evaluation, report MSE, MAE, sign accuracy with an explicit neutral/tie convention, and batch-size-one CPU inference latency. Include GPU latency only as a separately labeled experiment. Use `model.eval()` and `torch.inference_mode()`.

## 8. Evaluator abstraction and MCTS

All nonterminal leaf evaluators share the same interface:

```python
from typing import Protocol

class Evaluator(Protocol):
    def evaluate(self, state: GameState) -> float:
        """Return a value in [-1, 1] from the side-to-move perspective."""
        ...
```

Implement interchangeable evaluators:

| Evaluator | Purpose |
|---|---|
| `RolloutEvaluator` | Classical MCTS baseline using random legal playouts |
| `MaterialEvaluator` | Cheap heuristic baseline using normalized material balance |
| `NeuralEvaluator` | Loads any value model/checkpoint and performs inference |
| `ReferenceEvaluator` | Optional high-cost diagnostic/upper reference, not required in main search sweep |

Use documented material weights (e.g. pawn 1, knight/bishop 3, rook 5, queen 9, king excluded) and a fixed bounded transformation. Rollouts should terminate at actual game endings or a configured maximum ply cap. If a rollout is truncated, use a declared fallback (e.g. neutral 0) and record truncation frequency; do not silently report truncated games as draws. Ensure returned rollout outcomes are converted to the starting leaf player's perspective.

### UCT search

Implement selection, expansion, evaluation, and backpropagation from scratch. Use a fixed exploration constant across evaluator comparisons (pilot default: `sqrt(2)`, configurable and documented). With each node storing statistics from its own side-to-move perspective, select a child using:

$$\operatorname{UCT}(s,a)=-\bar V(s')+c\sqrt{\frac{\log N(s)}{N(s')}}.$$

Here `s'` is the child state; the negative sign converts the child's value to the parent player's perspective. Unvisited children must be explored before using finite UCT scores. An equivalent parent-perspective edge-statistic design is acceptable if implemented consistently and tested.

- Expand one legal unvisited action per simulation, then evaluate its leaf (or return exact terminal utility).
- Alternate value signs on each backpropagation step.
- Choose the root action by maximum visit count, with a documented deterministic or seeded tie-breaking rule.
- Use the same tree policy, action ordering/tie policy, exploration constant, and final action selection across all evaluators.
- Start each independent benchmark trial with a fresh tree. Do not carry search statistics between different evaluators or budgets. Optional prefix-reuse benchmarks must be separately identified if added later.
- Support simulation-limited and wall-clock-limited searches. In wall-clock mode, check the deadline between simulations and record any overshoot; do not interrupt a simulation midway. Define behavior when no simulation completes (e.g. seeded legal fallback).
- Return the chosen move, completed simulations, expanded nodes, root visit counts, root action estimates, elapsed time, and evaluator-call/time statistics. Record exact terminal evaluations separately from evaluator calls.

Simulation budgets for the initial sweep: `[1, 4, 16, 64, 256, 1024]`. Treat these as configurable and run smaller smoke-test budgets first.

## 9. Reference benchmark and metrics

Build a fixed, independent set of nonterminal positions with multiple legal moves. Use a mix of generation policies and game phases. Never use this set for training or hyperparameter selection.

Precompute a reference score for **every legal root action** using a stronger fixed reference-engine budget than the training labels. Start with a pilot (e.g. 50,000 nodes per action), validate feasibility, then freeze the final budget. Evaluate root-restricted actions or use successor search with a perspective conversion. Do not compare unrelated search depths or raw child-side scores without conversion.

Store for each benchmark position:

```text
position_id, fen, move_history, legal_actions,
reference_action_scores, raw_reference_scores, best_action(s),
action_gap, reference_engine_config, reference_budget
```

Use the same centipawn-to-value transformation as training for normalized action scores, including mate/terminal handling. Raw scores remain available for diagnostics. Define the reference best action(s) from the precomputed action scores, not a separate engine call. Scores may saturate; report ties and consider raw-score diagnostics rather than presenting all normalized differences as uniquely informative.

### Primary decision metric: reference move regret

$$R(s,\hat a)=\max_a Q_{\mathrm{ref}}(s,a)-Q_{\mathrm{ref}}(s,\hat a).$$

All action scores are in the root player's perspective, so regret is nonnegative and lies in `[0,2]` for normalized targets. It measures agreement with the finite-budget reference evaluator, not exact game-theoretic optimality.

Also measure best-action agreement (accept any tied best action under a documented tolerance), average/median regret, and latency distributions. Avoid treating exact move matching as the only quality measure.

### Timing protocol

- Use `time.perf_counter()` for decision latency.
- Preload models, construct evaluators, and warm up inference outside timed trials. Include game encoding, inference, tree operations, and legal move generation in end-to-end search time.
- Fix CPU thread counts, device, and software environment. Record hardware and software versions.
- Use the same instrumentation and timing boundaries for all methods. If evaluator timing instrumentation is expensive, measure its overhead or separate detailed profiling from primary latency benchmarks.
- Synchronize CUDA when required for GPU measurements. Do not mix CPU and GPU timings without explicit labels.
- Use multiple search seeds or repeated timing trials where feasible. Report median and dispersion; use paired position comparisons and position-level bootstrap confidence intervals where appropriate.

## 10. Experiments and figures

### Experiment A — Capacity vs. accuracy

- Independent variable: trainable parameter count.
- Dependent variables: held-out MSE, MAE, sign accuracy, inference latency.
- Use identical data splits and training protocol for all models.
- Figure: log-scale parameter count vs. held-out error; inference latency vs. capacity as a secondary figure.

### Experiment B — Accuracy vs. search efficiency

- Compare rollout, material, and trained neural evaluators on the same benchmark positions and simulation budgets.
- Include final/best checkpoints and selected intermediate checkpoints for finer accuracy variation.
- Figure: simulation count (log x-axis) vs. mean reference regret, one curve per evaluator, with uncertainty intervals.
- Secondary analysis: relate held-out value error to search regret at fixed budgets or the smallest tested budget that meets a prespecified regret threshold. Report failures to reach the threshold as censored/not reached, not as zero or an arbitrary successful budget. Search quality need not improve monotonically for every position.

### Experiment C — Decision quality vs. computational cost

- First plot regret against measured end-to-end search time from fixed-simulation runs.
- Then perform a separate fixed-time sweep with budgets chosen from pilot timings (e.g. 10, 50, 100, 500 ms and 1 s, if feasible).
- Report actual completed simulations and any time-budget overshoot.
- Figure: wall-clock decision time vs. regret (log x-axis where appropriate). Identify trade-offs or Pareto-optimal evaluators without assuming a crossover exists.

### Experiment D — Action-gap analysis

Define the reference action gap for positions with at least two legal actions:

$$\Delta(s)=Q_{\mathrm{ref}}(s,a^*)-\max_{a\ne a^*}Q_{\mathrm{ref}}(s,a).$$

Use `0` when the top actions tie. Stratify the benchmark by action gap (e.g. quantiles with tie handling; record bin definitions and counts). Examine regret and action agreement as functions of value approximation error and search budget within each bin.

Optionally measure one-step neural action scores `-V_theta(s')` (using exact terminal utility when applicable) and compare them to reference action scores. This gives a more direct action-ranking diagnostic than overall state MSE. Keep it distinct from the MCTS output.

### Raw experimental records

Write one row per position × evaluator/checkpoint × budget × seed/trial, with at least:

```text
run_id, position_id, evaluator, checkpoint_id, model_parameters,
training_seed, search_seed, budget_type, requested_budget,
completed_simulations, expanded_nodes, evaluator_calls,
elapsed_seconds, evaluator_seconds, chosen_move,
reference_best_value, chosen_reference_value, regret,
best_action_agreement, action_gap, rollout_truncations
```

Use CSV or Parquet for raw results, JSON for run metadata, and PDF/SVG (plus optional PNG) for figures. Preserve raw results; regenerate all aggregate tables and figures from saved records. Include a config snapshot and dataset/benchmark identifiers with each run.

## 11. Mathematical investigation

The mathematical report should discuss UCT, exploration/exploitation, state-value approximation, and the relationship between prediction errors and action selection.

A starting proposition:

If `|Q_hat(s,a) - Q(s,a)| <= epsilon` for every legal action and the unique best action has action gap `Delta(s) > 2 epsilon`, then the approximate action-value maximizer equals the true maximizer. More generally, the regret of the approximate maximizer is at most `2 epsilon` under this uniform bound.

This is a bound on **action-value approximation**, not a direct finite-sample guarantee for UCT using a learned leaf-state evaluator. Do not claim that a measured test MSE provides a uniform error bound or that the theorem automatically applies to MCTS. Explain the distinctions among value-model error, action-value error, finite-search uncertainty, and finite-budget reference-engine error.

For computational cost, start with the decomposition:

$$T_{\mathrm{decision}}\approx N_{\mathrm{simulations}}\left(\overline{T}_{\mathrm{tree}}+\overline{T}_{\mathrm{evaluation}}\right).$$

Evaluate whether observed costs support this approximation, acknowledging terminal leaves, variable rollout length, caching, tree depth, and other overhead. The central empirical question is when better evaluation makes reduced exploration worthwhile.

## 12. Implementation milestones and acceptance criteria

### M0 — Environment and repository scaffold

- Inspect repository; create/install package, configs, test setup, and README.
- Verify Pyffish and Fairy-Stockfish installation, variant identifier, starting FEN, legal moves, and UCI evaluation.
- Record the actual commands, engine version, and dependency versions.
- **Acceptance:** a documented smoke command can initialize a legal mini-chess game and return a real reference evaluation, or the missing dependency is explicitly reported with a verified installation path.

### M1 — Game abstraction and engine adapter

- Implement `GameState`, encoding, terminal checks, and persistent UCI adapter.
- **Acceptance:** tests for starting state, legal/illegal moves, immutable transitions, known checkmate/stalemate and repetition/draw fixtures where supported, board encoding, score parsing, and value perspective. Live-engine integration tests should skip explicitly when the binary is absent, while pure unit tests run without it.

### M2 — Classical MCTS and heuristic evaluators

- Implement UCT, tree nodes, selection/expansion/backup, rollout and material evaluation.
- Test first on small deterministic synthetic two-player trees with known outcomes, then mini-chess tactical positions.
- **Acceptance:** sign alternation correct, terminal leaves bypass evaluator, visit counts consistent, unvisited actions explored, returned moves legal, seeded runs reproducible, forced win preferred under an adequate budget, rollout truncation recorded, and time-budget behavior documented.

### M3 — Dataset pipeline

- Generate a tiny smoke dataset, label positions, assign disjoint splits, and persist metadata. Then expose commands for the 1,000-position pilot.
- **Acceptance:** valid reachable positions, bounded labels, correct score perspective, terminal/mate handling, restartable outputs, no cross-split game IDs or encoding-key duplicates, reproducible split manifest, and measured labeling throughput.

### M4 — Value networks and trainer

- Implement configurable MLP, data loader, training loop, validation, checkpoint save/load, and inference evaluator.
- **Acceptance:** correct parameter counts and shapes; finite outputs/gradients; decreasing loss when overfitting a small consistent fixture; checkpoint reload reproduces predictions; CPU search can use any checkpoint. CUDA optional for smoke test.

### M5 — Full benchmark infrastructure

- Build independent benchmark positions and cache reference action scores. Implement fixed-simulation and fixed-time sweeps with raw result storage.
- **Acceptance:** tiny end-to-end run compares rollout, material, and at least one neural model; regret computed correctly; timing and metadata fields populated; reruns do not overwrite unrelated results; benchmark engine is not called during neural MCTS.

### M6 — Analysis and reproducibility

- Implement plot scripts and aggregate metrics from saved results.
- **Acceptance:** figures and tables regenerate without training or search; plots show units, evaluator names, and trial counts; reported uncertainty and aggregation methods documented.

### M7 — Full experiments (explicit launch after pilot)

- Freeze dataset/benchmark manifests and final configs, generate full data, train all widths/seeds, run sweeps, and create figures.
- Do not execute this stage automatically in an initial coding session. Provide commands and a pilot-based resource estimate first.

## 13. Command-line workflow

Expose a simple reproducible workflow. The commands below are the intended interface; implement consistently or update README if the actual CLI differs. Each script should accept `--help`, config overrides as needed, and explicit output paths/run identifiers. Provide a small `smoke` config or flags with reduced budgets.

```bash
# Setup and unit tests
python -m pip install -e '.[dev]'
pytest -q

# Dataset generation and preparation (pilot)
python scripts/generate_positions.py --config configs/dataset.yaml --limit 1000
python scripts/label_positions.py --config configs/dataset.yaml
python scripts/prepare_dataset.py --config configs/dataset.yaml

# Train one model, then the configured family
python scripts/train_value.py --config configs/training.yaml --model configs/models/tiny.yaml
python scripts/train_all.py --config configs/training.yaml

# Benchmark preparation and experiments
python experiments/accuracy_vs_search.py --config configs/benchmark.yaml --prepare-reference
python experiments/capacity_vs_accuracy.py --config configs/benchmark.yaml
python experiments/accuracy_vs_search.py --config configs/benchmark.yaml
python experiments/quality_vs_compute.py --config configs/benchmark.yaml

# Analysis only (read existing result files)
python analysis/plot_value_accuracy.py --results results/experiments
python analysis/plot_search_efficiency.py --results results/experiments
python analysis/plot_compute_efficiency.py --results results/experiments
```

The reference preparation command must not silently regenerate a benchmark if a compatible cached artifact already exists. Require an explicit regeneration flag or a new benchmark ID when settings change.

## 14. References and final deliverables

Original theoretical motivation: Kocsis & Szepesvári, *Bandit Based Monte-Carlo Planning* (2006), DOI: https://doi.org/10.1007/11871842-29; Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (2017), https://arxiv.org/abs/1712.01815; Silver et al., *Mastering the game of Go with deep neural networks and tree search* (2016), https://doi.org/10.1038/nature16961.

Final deliverables:

- Working mini-chess environment and interchangeable evaluator-based MCTS.
- Reproducible supervised dataset pipeline and trained value-network family.
- Independent reference benchmark with cached action evaluations.
- Raw experimental measurements, run metadata, and reproducible figures addressing the research questions.
- Tests, dependency/setup instructions, and documented limitations.
- Mathematical report that distinguishes empirical findings from theoretical guarantees.

**Start now with M0 and M1.** If those pass, proceed to the small synthetic-tree tests and classical MCTS in M2, then a minimal end-to-end pipeline when feasible. Do not prioritize training a large network before the game state, engine integration, and search semantics are verified. Keep the primary goal in focus: characterize the exchange between learned evaluation and explicit exploration, not merely build a strong chess agent.
