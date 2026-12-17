"""Compare fixed-simulation UCT and one-ply greedy decisions on frozen positions."""
import argparse
import json
import os
from random import Random

from pilot_io import append_trials, arguments, inputs
from neural_mcts.data.pilot import states
from neural_mcts.evaluation.material import MaterialEvaluator
from neural_mcts.evaluation.neural import NeuralEvaluator
from neural_mcts.evaluation.rollout import RolloutEvaluator
from neural_mcts.game.state import GameState
from neural_mcts.metrics import decision_metrics, greedy, spearman
from neural_mcts.models.value import load_checkpoint
from neural_mcts.search.mcts import search


def measure(args: argparse.Namespace, mode: str) -> None:
    """Run paired decisions; greedy occurs only in the fixed-simulation script."""
    meta, reference, paths = inputs(args)
    sc = meta["config"]["search"]
    nets = {}
    for name, path in paths.items():
        model, checkpoint = load_checkpoint(path)
        if checkpoint["dataset_id"] != meta["dataset_id"]:
            raise ValueError("Checkpoint dataset mismatch")
        evaluator = NeuralEvaluator(model)
        evaluator.evaluate(GameState())
        nets[name] = evaluator, checkpoint
    jobs = []
    for i, _ in enumerate(reference["benchmark"]):
        for name in ["material","rollout",*nets]:
            if mode == "simulations" and name in nets:
                jobs.append((i,name,"greedy",0,0))
            for budget in sc[mode]:
                for seed in sc["seeds"]:
                    jobs.append((i,name,mode,budget,seed))
    Random(539).shuffle(jobs)
    shard = os.getenv("GARDNER_SHARD") if mode == "simulations" else None
    if shard is not None:
        index, count = map(int, shard.split("/"))
        if not 0 <= index < count <= 4:
            raise ValueError("Expected zero-based shard index/count, at most four")
        jobs = jobs[index::count]
    filename = f"quality-{index}-of-{count}.csv" if shard else f"{mode}.csv"
    with append_trials(args.out / filename) as (done, save):
        for i, name, kind, budget, seed in jobs:
            entry = reference["benchmark"][i]
            position = entry["position"]
            key = f"{position['position_id']}/{name}/{kind}/{budget}/{seed}"
            if key in done:
                continue
            state = next(states([position]))[1]
            checkpoint = {}
            if name in nets:
                evaluator, checkpoint = nets[name]
            elif name == "material":
                evaluator = MaterialEvaluator()
            else:
                evaluator = RolloutEvaluator(sc["rollout_cap"], seed)
            if kind == "greedy":
                trial = greedy(state, evaluator)
                scores = trial.pop("scores")
                trace = dict(completed_simulations=None, expanded_nodes=None, overshoot_seconds=None,
                             action_scores=json.dumps(scores), rank_rho=spearman(scores, entry["scores"]), **trial)
            else:
                result = search(state, evaluator, **{kind:budget}, seed=seed)
                trace = dict(completed_simulations=result.simulations, expanded_nodes=result.expanded_nodes,
                    overshoot_seconds=result.overshoot_seconds, action_scores=json.dumps(result.values), rank_rho=None,
                    chosen_move=result.move, elapsed_seconds=result.elapsed_seconds, evaluator_calls=result.evaluator_calls,
                    evaluator_seconds=result.evaluator_seconds, terminal_evaluations=result.terminal_evaluations)
            save(key, dict(run_id=meta["run_id"], position_id=position["position_id"], evaluator=name,
                checkpoint_id=name if checkpoint else None, model_parameters=checkpoint.get("parameters"),
                training_seed=checkpoint.get("training_seed"), search_seed=seed if kind!="greedy" else None,
                budget_type=kind, requested_budget=budget if kind!="greedy" else None,
                rollout_truncations=getattr(evaluator,"truncations",0), **trace,
                **decision_metrics(entry["scores"], trace["chosen_move"])))


if __name__ == "__main__":
    measure(arguments(__doc__), "simulations")
