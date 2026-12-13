from dataclasses import dataclass

import pytest

from neural_mcts.search.mcts import search


@dataclass(frozen=True)
class Tree:
    # Both choices have a forced reply. The grandchild is the root player's turn.
    name: str = "root"

    def legal_moves(self):
        return {"root": ["loss", "win"], "win": ["+"], "loss": ["-"]}.get(self.name, [])

    def apply_move(self, move):
        assert move in self.legal_moves()
        return Tree(move)

    def is_terminal(self):
        return self.name in {"+", "-"}

    def terminal_value(self):
        return {"+": 1, "-": -1}[self.name]


class Neutral:
    def evaluate(self, state):
        assert not state.is_terminal()
        return 0


def test_two_ply_minimax_and_accounting():
    root = Tree()
    for budget in (1, 2, 64):
        result = search(root, Neutral(), simulations=budget, seed=12)
        assert sum(result.visits.values()) == result.simulations == budget
        assert result.evaluator_calls + result.terminal_evaluations == budget
        assert result.expanded_nodes == min(4, budget)
        if budget == 2:
            assert result.visits == {"loss": 1, "win": 1}
    assert result.move == "win"
    assert result.values["win"] > 0 > result.values["loss"]
    repeat = search(root, Neutral(), simulations=64, seed=12)
    assert (repeat.visits, repeat.values) == (result.visits, result.values)


def test_zero_time_and_overshoot(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("neural_mcts.search.mcts.perf_counter", lambda: now[0])
    result = search(Tree(), Neutral(), seconds=0, seed=7)
    assert result.move in Tree().legal_moves()
    assert result.simulations == result.evaluator_calls == 0
    assert all(v is None for v in result.values.values())
    assert result.overshoot_seconds == result.elapsed_seconds

    class Slow:
        def evaluate(self, state):
            now[0] += .05
            return 0

    result = search(Tree(), Slow(), seconds=.02, seed=7)
    assert result.simulations == 1 and result.overshoot_seconds > 0
    assert result.elapsed_seconds >= result.evaluator_seconds >= .05


def test_terminal_root():
    with pytest.raises(ValueError):
        search(Tree("+"), Neutral(), simulations=1)


def test_rollout_perspective_and_exact_cap_boundary():
    from neural_mcts.evaluation.rollout import RolloutEvaluator
    evaluator = RolloutEvaluator(max_plies=1)
    assert evaluator.evaluate(Tree("win")) == -1
    assert evaluator.evaluate(Tree("loss")) == 1
    assert evaluator.truncations == 0
    assert evaluator.evaluate(Tree()) == 0
    assert evaluator.truncations == 1


def test_opponent_can_refute_an_apparently_winning_line():
    @dataclass(frozen=True)
    class Trap(Tree):
        def legal_moves(self):
            return {"root": ["trap", "safe"], "trap": ["+", "-"], "safe": ["draw"]}.get(self.name, [])

        def apply_move(self, move):
            return Trap(move)

        def is_terminal(self):
            return self.name in {"+", "-", "draw"}

        def terminal_value(self):
            return {"+": 1, "-": -1, "draw": 0}[self.name]

    result = search(Trap(), Neutral(), simulations=128, seed=2)
    assert result.move == "safe"
    assert result.values["trap"] < 0 == result.values["safe"]


def test_three_ply_search_against_exhaustive_negamax():
    # The player at depth three is the opponent. These are that player's utilities.
    outcomes = {"aaa": 1, "aab": -1, "aba": -1, "abb": 0,
                "baa": -1, "bab": 0, "bba": 1, "bbb": 1}

    @dataclass(frozen=True)
    class Binary:
        path: str = ""

        def legal_moves(self):
            return [] if self.is_terminal() else ["a", "b"]

        def is_terminal(self):
            return self.path in outcomes

        def apply_move(self, move):
            return Binary(self.path + move)

        def terminal_value(self):
            return outcomes[self.path]

    def exact(state):
        if state.is_terminal():
            return state.terminal_value()
        return max(-exact(state.apply_move(move)) for move in state.legal_moves())

    root = Binary()
    actions = {move: -exact(root.apply_move(move)) for move in root.legal_moves()}
    assert actions == {"a": 1, "b": -1}
    for seed in (0, 3, 7, 11):
        result = search(root, Neutral(), simulations=128, seed=seed)
        assert result.move == "a" and result.values["a"] > 0 > result.values["b"]


def test_debug_observer_reconstructs_the_next_simulation():
    import math
    from neural_mcts.search.mcts import uct_score

    previous = {}
    predicted = None

    def observe(root):
        nonlocal predicted
        visited = [move for move, child in root.children.items()
                   if child.visits != previous.get(move, 0)]
        assert len(visited) == 1
        if predicted is not None:
            assert predicted == visited[0]
        previous.update({move: child.visits for move, child in root.children.items()})
        predicted = root.unvisited[-1] if root.unvisited else max(
            root.children, key=lambda m: uct_score(math.log(root.visits),
                -root.children[m].total / root.children[m].visits, root.children[m].visits, math.sqrt(2)))
    inspected = search(Tree(), Neutral(), simulations=64, seed=7, observe_root=observe)
    plain = search(Tree(), Neutral(), simulations=64, seed=7)
    assert inspected.visits == plain.visits and inspected.values == plain.values
