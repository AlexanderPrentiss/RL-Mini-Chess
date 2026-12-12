"""Uniform legal playouts with a recorded administrative cap."""
from random import Random

from .base import State


class RolloutEvaluator:
    """Create a fresh evaluator per trial to reset its RNG and counters."""

    def __init__(self, max_plies: int = 80, seed: int = 0):
        if type(max_plies) is not int or max_plies < 0:
            raise ValueError("max_plies must be a nonnegative integer")
        self.max_plies = max_plies
        self.rng = Random(seed)
        self.calls = 0
        self.truncations = 0

    def evaluate(self, state: State) -> float:
        """Return leaf-side outcome, or neutral zero for a truncated playout."""
        self.calls += 1
        for ply in range(self.max_plies + 1):
            if state.is_terminal():
                return state.terminal_value() * (-1 if ply % 2 else 1)
            if ply < self.max_plies:
                state = state.apply_move(self.rng.choice(sorted(state.legal_moves())))
        self.truncations += 1
        return 0.0
