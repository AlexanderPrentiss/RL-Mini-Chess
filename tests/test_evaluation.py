import math

from neural_mcts.evaluation.material import MaterialEvaluator
from neural_mcts.evaluation.rollout import RolloutEvaluator
from neural_mcts.game.state import GameState
from neural_mcts.search.mcts import search


def test_material_perspective():
    material = MaterialEvaluator()
    for side, sign in (("w", 1), ("b", -1)):
        state = GameState(f"4k/5/5/5/KQ3 {side} - - 0 1")
        assert material.evaluate(state) == sign * math.tanh(.9)


def test_tactical_search():
    state = GameState("k4/5/1QK2/5/5 w - - 0 1")
    result = search(state, MaterialEvaluator(), simulations=256, seed=3)
    assert state.apply_move(result.move).terminal_value() == -1
    assert result.values[result.move] == 1


def test_rollout_seed_and_cap():
    state = GameState()
    trials = []
    for _ in range(2):
        evaluator = RolloutEvaluator(max_plies=5, seed=3)
        result = search(state, evaluator, simulations=20, seed=8)
        assert result.move in state.legal_moves()
        assert 0 < evaluator.truncations <= evaluator.calls == result.evaluator_calls
        trials.append((result.visits, result.values, evaluator.truncations))
    assert trials[0] == trials[1]


def test_color_reversal_promotion_and_evasion():
    fixtures = [
        ("K4/5/1qk2/5/5 b - - 0 1", {"b3b4"}, -1),
        ("k4/2P2/1K3/5/5 w - - 0 1", {"c4c5q", "c4c5r"}, -1),
        ("k4/R4/1K3/5/5 b - - 0 1", {"a5b5"}, None),
    ]
    for fen, optimal, outcome in fixtures:
        state = GameState(fen)
        if outcome is None:
            assert set(state.legal_moves()) == optimal
        else:
            mates = {move for move in state.legal_moves()
                     if (child := state.apply_move(move)).is_terminal() and child.terminal_value() == -1}
            assert mates == optimal
        for seed in (3, 7):
            result = search(state, MaterialEvaluator(), simulations=64, seed=seed)
            assert result.move in optimal
            if outcome is not None:
                assert result.values[result.move] == 1


def test_capture_into_exact_draw():
    state = GameState("5/1k3/1Q3/5/4K b - - 0 1")
    assert set(state.legal_moves()) == {"b4b3", "b4a5", "b4c5"}
    result = search(state, MaterialEvaluator(), simulations=16, seed=7)
    assert result.move == "b4b3"
    assert state.apply_move(result.move).terminal_value() == result.values[result.move] == 0
