"""Check independent reference stability, then freeze scores for every benchmark action."""
import argparse
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from neural_mcts.data import workers
from neural_mcts.data.pilot import digest, directory_lock, read_json, records, score, states, write_json
from neural_mcts.evaluation.material import MaterialEvaluator
from neural_mcts.game.engine import ReferenceEngine, engine_path
from neural_mcts.game.state import GameState
from neural_mcts.metrics import decision_metrics, ranking, spearman
from neural_mcts.search.mcts import search


def reference(state: GameState, engine: ReferenceEngine, nodes: int, tau: float, jobs=None) -> dict:
    """Score all actions from one root perspective, including exact endings."""
    start = perf_counter()
    moves = sorted(state.legal_moves())
    if jobs:
        raw = dict(zip(moves, jobs.map(workers.action, ((state, nodes, tau, m) for m in moves))))
    else:
        raw = {m: score(state, engine, nodes, tau, m) for m in moves}
    values = {a: item["value_target"] for a, item in raw.items()}
    ties, gap = ranking(values)
    return dict(raw=raw, scores=values, best=ties, gap=gap, nodes=nodes, seconds=perf_counter()-start)


def prepare(data: Path, out: Path, config: Path) -> None:
    """Prepare one immutable single-writer reference cache."""
    with directory_lock(out):
        _prepare(data, out, config)


def _prepare(data: Path, out: Path, config: Path) -> None:
    cfg = tomllib.loads(config.read_text())
    sc = cfg["search"]
    low, high = sc["reference_nodes"], sc["stronger_nodes"]
    manifest = read_json(data / "manifest.json")
    if not manifest["config"]["label_nodes"] < low < high:
        raise ValueError("Reference budgets must exceed labeling budget")
    if digest(data / "positions.jsonl") != manifest["raw_sha256"]:
        raise ValueError("Position fingerprint mismatch")
    protocol = dict(raw_sha256=manifest["raw_sha256"], dataset_id=manifest["dataset_id"],
                    tau=manifest["config"]["tau"], config=cfg, version=1,
                    binary=digest(Path(engine_path())), threads=1, hash_mb=16, nnue=False)
    cached = out / "reference.json"
    if cached.exists():
        if read_json(cached)["protocol"] != protocol:
            raise ValueError("Incompatible reference cache. Select a new directory.")
        return
    rows = records(data / "positions.jsonl")
    dev, benchmark, regrets = [], [], {b: [] for b in sc["simulations"][:2]}
    start = perf_counter()
    with ReferenceEngine() as engine, workers.pool() as jobs:
        def cached_root(state, nodes):
            key = digest(data / "manifest.json")[:16] + protocol["binary"][:16]
            path = out / f'{key}-{row["position_id"]}-{nodes}.json'
            if not path.exists():
                write_json(path, reference(state, engine, nodes, protocol["tau"], jobs))
            return read_json(path)
        for row, state in states([r for r in rows if r["split"] == "development"]):
            l = cached_root(state, low)
            h = cached_root(state, high)
            differences = [abs(l["scores"][m]-v) for m,v in h["scores"].items()]
            dev.append(dict(position_id=row["position_id"], low=l, high=h,
                agreement=bool(set(l["best"]) & set(h["best"])), mean_change=float(np.mean(differences)),
                gap_change=h["gap"]-l["gap"], rho=spearman(l["scores"], h["scores"])))
            for budget in regrets:
                result = search(state, MaterialEvaluator(), simulations=budget, seed=sc["seeds"][0])
                regrets[budget].append(decision_metrics(h["scores"], result.move)["regret"])
        # Predetermined: spend the larger budget if top sets agree on fewer than 90%.
        chosen = high if sc.get("force_high", False) or np.mean([d["agreement"] for d in dev]) < .9 else low
        # Round development material regret up to the next 0.05 before opening benchmark scores.
        thresholds = sorted({max(.05, float(np.ceil(np.mean(v)*20)/20)) for v in regrets.values()})
        thresholds = sc.get("thresholds", thresholds)
        for row, state in states([r for r in rows if r["split"] == "benchmark"]):
            benchmark.append(dict(position=row, **cached_root(state, chosen)))
        write_json(cached, dict(protocol=protocol, engine=engine.version, development=dev,
                   benchmark=benchmark, chosen_nodes=chosen, thresholds=thresholds,
                   development_material_regrets=regrets, seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.out, args.config)
