"""Independently verify coverage, score perspective accounting and pairing of saved trials."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neural_mcts.data.pilot import digest, read_json, states
from neural_mcts.metrics import decision_metrics, spearman


def check(data: Path, run: Path) -> None:
    meta = read_json(run / "run.json")
    cache = data / "reference/reference.json"
    assert digest(cache) == meta["reference_id"]
    ref = read_json(cache)
    indexed = {r["position"]["position_id"]:r for r in ref["benchmark"]}
    for entry in indexed.values():
        row, root = next(states([entry["position"]]))
        assert set(root.legal_moves()) == set(entry["scores"]) == set(entry["raw"])
        for move, raw in entry["raw"].items():
            assert raw["value_target"] == entry["scores"][move]
            child = root.apply_move(move)
            if child.is_terminal():
                assert raw["value_target"] == -child.terminal_value()
    methods = {"material","rollout",*meta["checkpoints"]}
    cfg = meta["config"]["search"]
    for mode in ("simulations","seconds"):
        df = pd.read_csv(run / f"{mode}.csv")
        all_keys = {(p,m,mode,b,s) for p in indexed for m in methods for b in cfg[mode] for s in cfg["seeds"]}
        if mode == "simulations":
            all_keys |= {(p,m,"greedy",0,0) for p in indexed for m in meta["checkpoints"]}
        keys = set()
        for row in df.fillna({"requested_budget":0,"search_seed":0}).itertuples():
            keys.add((row.position_id,row.evaluator,row.budget_type,row.requested_budget,row.search_seed))
            scores = indexed[row.position_id]["scores"]
            correct = decision_metrics(scores, row.chosen_move)
            assert all(np.isclose(getattr(row,k),v) for k,v in correct.items())
            assert 0 <= row.evaluator_seconds <= row.elapsed_seconds
            if row.budget_type == "greedy":
                actions = json.loads(row.action_scores)
                assert set(actions) == set(scores) and actions[row.chosen_move] == max(actions.values())
                assert row.evaluator_calls + row.terminal_evaluations == len(actions)
                rho = spearman(actions,scores)
                assert pd.isna(row.rank_rho) if rho is None else np.isclose(rho,row.rank_rho)
            else:
                assert row.evaluator_calls + row.terminal_evaluations == row.completed_simulations
                if mode == "simulations":
                    assert row.completed_simulations == row.requested_budget
                else:
                    assert np.isclose(row.overshoot_seconds,max(0,row.elapsed_seconds-row.requested_budget))
        assert keys == all_keys and len(df) == len(keys) and df.trial_key.is_unique


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    check(args.data, args.run)
    print("All legal actions, paired trials, regret, ranks, call counts and timing fields verified.")
