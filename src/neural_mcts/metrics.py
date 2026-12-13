"""Root-side decision metrics for the fixed Gardner experiment."""
from time import perf_counter

import numpy as np
import pandas as pd

from .evaluation.base import Evaluator
from .game.state import GameState

TOL = 1e-8


def ranking(scores: dict[str, float]) -> tuple[list[str], float]:
    """Return all tied best moves and the best-to-second gap, zero for ties."""
    ordered = sorted(scores, key=scores.get, reverse=True)
    best = scores[ordered[0]]
    ties = [a for a in ordered if best - scores[a] <= TOL]
    return ties, 0.0 if len(ties) > 1 else best - scores[ordered[1]]


def spearman(left: dict[str, float], right: dict[str, float]) -> float | None:
    """Correlation of per-position average ranks, undefined for constant vectors."""
    if left.keys() != right.keys():
        raise ValueError("Different action sets")
    x = pd.Series(left).rank().to_numpy()
    y = pd.Series([right[a] for a in left]).rank().to_numpy()
    if min(np.ptp(x), np.ptp(y)) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def decision_metrics(scores: dict[str, float], move: str) -> dict:
    best = max(scores.values())
    regret = best - scores[move]
    return dict(reference_best_value=best, chosen_reference_value=scores[move],
                regret=regret, best_action_agreement=int(regret <= TOL), action_gap=ranking(scores)[1])


def greedy(state: GameState, evaluator: Evaluator) -> dict:
    """Time every legal successor including transitions, encoding and exact terminals."""
    start = perf_counter()
    scores = {}
    calls = 0
    evaluator_seconds = 0.0
    for move in sorted(state.legal_moves()):
        child = state.apply_move(move)
        if child.is_terminal():
            scores[move] = -child.terminal_value()
        else:
            before = perf_counter()
            scores[move] = -evaluator.evaluate(child)
            evaluator_seconds += perf_counter() - before
            calls += 1
    chosen = max(scores, key=scores.get)
    elapsed = perf_counter() - start
    return dict(chosen_move=chosen, scores=scores, elapsed_seconds=elapsed,
                evaluator_calls=calls, evaluator_seconds=evaluator_seconds,
                terminal_evaluations=len(scores)-calls)
