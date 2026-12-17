# Desktop pilot — preliminary technical record

Base 101aaf0 already supplied the serial research scripts, CLI and terminal viewer. Use this directory for the separate CUDA run. Earlier README measurements belong to a different run. No full sweep has been launched.

## Reproduction

From the repository root, use the engine revision/build in the root README and its FAIRY_STOCKFISH_PATH export. Use Python 3.12 with the editable dev and research dependencies, including CUDA-enabled torch 2.14.0+cu130. This run used the desktop's existing CUDA packages via a project-local environment. Keep logical CPU 2 available and run these commands sequentially. Timing scripts assume fresh output directories. Use a new worktree for independent repeats.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 gardner-smoke --config configs/smoke.toml --simulations 16 --seed 7
nice -n 15 python -m neural_mcts.watch --delay 0 --max-plies 2 --simulations 4
nice -n 15 python -m pytest -q
bash scripts/desktop.sh
bash scripts/quality.sh
nice -n 15 python scripts/check_replication.py
bash scripts/scaling.sh
nice -n 15 python scripts/desktop_stats.py
nice -n 15 python scripts/training_speed.py
nice -n 15 python scripts/reference_speed.py
```

For analysis alone use the final line of scripts/desktop.sh with run=results/desktop and data=data/w1. CSVs and figures regenerate from saved trials. The fixed-work replication has its own directory and never supplies latency observations. The original parallel replication ran before the isolated pass. Journals resume labels, cached roots and individual decisions by ID. Training skips compatible completed widths. Preserve an interrupted partial width under a separate name before retrying that width. The cold scaling and reference checks require new destinations.

## Measurement boundaries

- configs/desktop.toml fixes seeds, 1,500-node labels, paired 6,000-node checks, 12,000/48,000-node development references, equal simulation counts and a soft 75 ms deadline. Ten roots per reference split, separate games, alternating turn, no duplicate input tensors. No repeated seed inference from this pilot.
- Absolute color planes plus turn omit history and clocks. Replayed histories govern exact adjudication. Scores are side-to-move with terminal overrides, signed mate utility and tanh(cp/400). Bound flags retained. Finite-budget reference regret is in normalized utility units. One engine supplies both training and reference judgments.
- Validation-selected weights only for primary comparisons. Epoch 0 and 5 are diagnostics. CPU forward medians exclude search, legal moves and encoding. Decision times include tree work. Between-simulation deadlines allow large overshoot. Training wall times include setup and checkpoint writes, with first-use overhead on width 16. The separate training microbenchmark excludes loading and validation, warms two epochs and times five with synchronized CUDA endpoints. Batch changes also change update count.
- Summaries average within root first. The 2,000-draw position bootstrap does not capture training-seed uncertainty. Ranks exclude constant vectors. Search returns the most visited child, so seeded expansion and ties can dominate at low budgets. Substitution uses first tested mean-regret crossing, with no interpolation. A crossing at the smallest budget gives no resolution below that floor.
- The full-size one-worker data collection is the canonical dataset. A development two-worker replay repeated prefixes and overlapped other activity. Use the separate matching 220-label scaling runs for worker comparisons. Engine instances use one thread, 16 MiB hash and ucinewgame per call. No engine runs during latency measurements.

## Evidence checklist for independent review

- Introduction — original proposal versus supervised labels, Gardner scope, primary sources below.
- Formulation — game/encoding.py, game/state.py, game/engine.py, search/mcts.py, models/value.py and metrics.py under src/neural_mcts. Check sign changes, action gaps, UCT and the units of each quantity.
- Results — desktop_stats.json, accuracy.csv, width_decisions.csv, paired_differences.csv, width_substitution.csv, per_game_mse.csv and timing checks. Verify figure numbering, captions and denominator choices independently.
- Conclusions — check development stability, score saturation, bounds, test-game count, threshold floor and deadline overshoot. Full-scale replication pending.

Primary source pointers

- [Kocsis and Szepesvári, ECML 2006, pp. 282–293](https://doi.org/10.1007/11871842_29)
- [Silver et al., Nature 529, 484–489 (2016)](https://www.nature.com/articles/nature16961)
- [Silver et al., Nature 550, 354–359 (2017)](https://www.nature.com/articles/nature24270)
- [Silver et al., arXiv 1712.01815 (2017)](https://arxiv.org/abs/1712.01815)

## Run log

- 45 tests passed including live engine, eight-example overfit, reload, serial/parallel equivalence. Smoke and two-ply terminal viewer passed. Independent check of 280 trials passed. Exact replication of all 220 fixed-work decisions and action scores across two shards. Analysis rebuild byte-identical.
- 69/7/7 train/validation/test games. 187 of 1,200 training-family labels are bounds, 627 have absolute utility at least .95. On 36 training rechecks, 2 sign changes and .0455 mean absolute utility change. Development top sets overlap on 8/10 roots, mean absolute change .0443, mean rank correlation .928 over 9 defined cases. 103 benchmark actions at 48k nodes. No bound flags on 329 reference action scores across both stages.
- Width 16/64 validation minima at epochs 4/1. Test MSE .5348/.5304. Greedy mean regret .5987/.2634, mean rank correlation .035/−.018 over 8 defined roots each. All methods .3599 at 4 simulations. Both selected networks .1665 at 16. At 32, material .1642, rollout .3656, widths 16/64 .3576/.2639. Width 16 epoch 5 reached .1576 at 32. Do not reselect checkpoints on benchmark scores.
- Rollout truncations 154/516 evaluator calls in fixed work. Mean rollout decision time 14.08 s at 32 versus .328–.337 s for the other primary methods. At 75 ms requested, rollout averaged 392 ms and 1.1 simulations, others 78–80 ms and 7. Both development thresholds (.55, .60) crossed at 4 by every method. Ratios 1 at the grid floor, uninformative for substitution.
- Clean 220-label run, 1/2/4 workers, 15.10/15.85/12.23 s (14.57/13.88/17.99 labels per wall second, 1/.95/1.23×). Reference reruns 16.00/11.86/9.83 s (1/1.35/1.63×). One observation per setting. Full 1,200-label serial run 82.02 s, optimized four-worker 43.86 s, matching logical outputs. Discarded two-worker development timing 217.39 s with redundant replay and concurrent work.
- At batch 64, width 16/64 warm resident CUDA 55.3/54.9k examples/s versus CPU 85.9/69.9k and pinned loader CUDA 40.4/40.8k. Model training on RTX 3090, CPU decisions. No GPU speed claim for larger widths.

## Review gate — unexecuted estimate

configs/desktop_proposal.toml is a smaller alternative to the existing full proposal. 5,000/625/625 positions, 20 development and 40 independent benchmark roots, four widths, two training and two search seeds, 25 epochs, one best checkpoint each. Keep the pilot exclusion file, four workers for collection and references, one thread for isolated timing. Reassess label bounds, saturation and threshold resolution on development only before freezing. At 6,000 nodes, allow roughly 4–24 min for data (6,250 divided by 18–27 labels/s with up to 4× node cost), about 25 s for 800 reference actions at 33/s. One million training examples at 55k/s would take 18 s for the measured small widths, allow minutes for unmeasured large widths and setup. Serial fixed work 40 × 2 × 112 × (.439 + 9 × .0105) seconds ≈ 80 min. Soft deadlines add at least 13 min plus overshoot, greedy roughly 36 s. Plan roughly 2–3 hours with overhead. The estimate depends on rollout lengths, CPU availability and larger models. No M7 authorization assumed.
