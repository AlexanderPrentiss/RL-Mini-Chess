from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from neural_mcts.game.state import GameState


def test_opening_and_immutable_transition():
    root = GameState()
    assert root.fen == "rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1"
    assert set(root.legal_moves()) == {"a2a3", "b2b3", "c2c3", "d2d3", "e2e3", "b1a3", "b1c3"}
    child = root.apply_move("a2a3")
    assert child.fen == "rnbqk/ppppp/P4/1PPPP/RNBQK b - - 0 1"
    assert child.moves == ("a2a3",) and root.moves == ()
    with pytest.raises(FrozenInstanceError):
        child.moves = ()
    with pytest.raises(ValueError):
        root.apply_move("a2a4")
    with pytest.raises(ValueError):
        root.terminal_value()


@pytest.mark.parametrize("fen, value", [
    ("k4/1Q3/2K2/5/5 b - - 0 1", -1),
    ("k4/2Q2/2K2/5/5 b - - 0 1", 0),
    ("4k/5/5/5/K4 w - - 0 1", 0),
    ("4k/5/5/5/KQ3 w - - 100 51", 0),
])
def test_adjudication(fen, value):
    state = GameState(fen)
    assert state.is_terminal() and state.terminal_value() == value
    assert not state.legal_moves()
    with pytest.raises(ValueError):
        state.apply_move("a1a2")


def test_history_dependent_draw():
    state = GameState("4k/5/5/5/KQ3 w - - 0 1")
    for move in ("b1b2", "e5d5", "b2b1", "d5e5") * 2:
        state = state.apply_move(move)
    assert state.terminal_value() == 0
    assert not GameState(state.fen).is_terminal()


def test_encoding_orientation_and_side():
    state = GameState()
    planes = state.encode()
    assert planes.shape == (13, 5, 5) and planes.dtype == np.float32
    assert planes[:12].sum() == 20 and planes[12].all()
    for col, plane in enumerate([3, 1, 2, 4, 5]):
        assert planes[plane, 4, col] == planes[plane + 6, 0, col] == 1
    assert planes[0, 3].all() and planes[6, 1].all()
    after = state.apply_move("b1c3").encode()
    assert not after[12].any() and after[1, 2, 2] and not after[1, 4, 1]
