"""Run one real, node-limited Gardner evaluation and print its metadata."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import tomllib

from .evaluation.material import MaterialEvaluator
from .search.mcts import search
from .game.engine import ReferenceEngine, engine_path
from .game.state import GameState, VARIANT


def main() -> None:
    """Command-line smoke test with optional TOML settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--engine")
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--simulations", type=int, help="Also run material UCT and score its choice")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())["engine"] if args.config else {}
    nodes = args.nodes if args.nodes is not None else config.get("nodes", 256)
    hash_mb = config.get("hash_mb", 16)
    state = GameState()
    with ReferenceEngine(args.engine, hash_mb, config.get("timeout_seconds", 10)) as engine:
        score = engine.evaluate(state, nodes)
        record = dict(
            variant=VARIANT, fen=state.fen, legal_moves=state.legal_moves(),
            engine=engine.version, executable=engine_path(args.engine),
            pyffish=version("pyffish"), nodes_requested=nodes, threads=1,
            hash_mb=hash_mb, nnue=False, tau=400, value=score.value(), **asdict(score),
        )
        if args.simulations is not None:
            decision = search(state, MaterialEvaluator(), simulations=args.simulations, seed=args.seed)
            judgment = engine.evaluate(state, nodes, move=decision.move)
            record.update(search=asdict(decision), evaluator="material", seed=args.seed,
                          chosen_action_reference=asdict(judgment))
        print(json.dumps(record))


if __name__ == "__main__":
    main()
