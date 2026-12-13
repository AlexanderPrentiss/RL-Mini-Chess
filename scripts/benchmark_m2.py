"""Small paired classical-search audit. Write trial data and separate wall-time profiles."""
import argparse
import cProfile
import csv
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import pstats
from random import Random
import subprocess
from time import perf_counter

import pyffish

from neural_mcts.evaluation.material import MaterialEvaluator
from neural_mcts.evaluation.rollout import RolloutEvaluator
from neural_mcts.game.state import GameState
from neural_mcts.search.mcts import search

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = {"opening": pyffish.start_fen("gardner"), "promotion": "k4/2P2/1K3/5/5 w - - 0 1"}
SEEDS = (3, 7, 11)
BUDGETS = (1, 4, 16)
ROLLOUT_CAP = 80
ORDER_SEED = 539


def run(position: str, method: str, budget: int, seed: int, profile: cProfile.Profile | None = None) -> dict:
    """Construct a fresh state, search tree and evaluator for one decision."""
    state = GameState(POSITIONS[position])
    evaluator = MaterialEvaluator() if method == "material" else RolloutEvaluator(ROLLOUT_CAP, seed)
    if profile:
        profile.enable()
    result = search(state, evaluator, simulations=budget, seed=seed)
    if profile:
        profile.disable()
    assert sum(result.visits.values()) == result.simulations == budget
    assert result.evaluator_calls + result.terminal_evaluations == budget
    row = asdict(result)
    for field in ("visits", "values"):
        row[field] = json.dumps(row[field])
    return dict(position=position, evaluator=method, budget=budget, seed=seed,
                truncations=getattr(evaluator, "truncations", 0), **row)


def group(filename: str, name: str) -> str:
    """Partition profiler self time by function owner, counting each interval once."""
    if "pyffish." in name or filename.endswith("/neural_mcts/game/state.py"):
        return "game"
    if filename.endswith("/neural_mcts/search/mcts.py"):
        return "tree"
    if "/neural_mcts/evaluation/" in filename:
        return "evaluator"
    return "other"


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run a fixed, shuffled trial schedule and independently profile its largest budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for CSVs and manifest")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    methods = ("material", "rollout")
    schedule = list(product(POSITIONS, methods, BUDGETS, SEEDS))
    Random(ORDER_SEED).shuffle(schedule)
    for method in methods:
        run("opening", method, 1, 0)
    trials = [run(*case) for case in schedule]
    save_csv(args.out / "trials.csv", trials)
    profiles = []
    functions = []
    for position, method, budget, seed in schedule:
        if budget != max(BUDGETS) or seed != SEEDS[0]:
            continue
        profiler = cProfile.Profile(timer=perf_counter)
        row = run(position, method, budget, seed, profiler)
        baseline = next(r for r in trials if all(r[k] == row[k] for k in
                        ("position", "evaluator", "budget", "seed")))
        for field in ("visits", "values", "move", "truncations", "terminal_evaluations"):
            assert row[field] == baseline[field]
        profiles.append(row)
        for (filename, line, name), (_, calls, own, cumulative, _) in pstats.Stats(profiler).stats.items():
            functions.append(dict(position=position, evaluator=method, budget=budget, seed=seed,
                                  group=group(filename, name), file=Path(filename).name,
                                  line=line, function=name, calls=calls, self_seconds=own,
                                  cumulative_seconds=cumulative))
    save_csv(args.out / "profile_trials.csv", profiles)
    save_csv(args.out / "profile_functions.csv", functions)
    sources = [Path(__file__).resolve(), *(ROOT / "src/neural_mcts").rglob("*.py")]
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    manifest = dict(positions=POSITIONS, histories=[], seeds=SEEDS, budgets=BUDGETS, evaluators=methods,
                    rollout_cap=ROLLOUT_CAP, exploration=math.sqrt(2), order_seed=ORDER_SEED,
                    warmup="one opening simulation per evaluator, seed 0", profile_seed=SEEDS[0],
                    clock="time.perf_counter", cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                    threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                    python=platform.python_version(), platform=platform.platform(), binding=pyffish.info(),
                    packages={k: version(k) for k in ("numpy", "pyffish", "pytest")},
                    base_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,text=True).strip(),
                    sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
