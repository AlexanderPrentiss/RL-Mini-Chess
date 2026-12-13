import pytest

pytest.importorskip("pandas")

from neural_mcts.metrics import decision_metrics, greedy, ranking, spearman
from neural_mcts.game.state import GameState
from neural_mcts.evaluation.material import MaterialEvaluator


def test_rank_regret_and_ties():
    values = dict(a=.5,b=.5,c=-1.)
    assert ranking(values) == (["a","b"],0)
    assert decision_metrics(values,"c")["regret"] == 1.5
    assert decision_metrics(values,"b")["best_action_agreement"] == 1
    assert spearman(values,dict(c=1.,b=.2,a=.2)) == -1
    assert spearman(values,dict(a=0,b=0,c=0)) is None


def test_greedy_exact_successors_and_perspective():
    root = GameState("K4/5/1qk2/5/5 b - - 0 1")
    result = greedy(root, MaterialEvaluator())
    assert result["chosen_move"] == "b3b4"
    assert result["scores"]["b3b4"] == 1
    assert result["scores"]["b3c4"] == 0
    assert result["evaluator_calls"] + result["terminal_evaluations"] == len(root.legal_moves())
