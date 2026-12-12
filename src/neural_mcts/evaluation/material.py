"""Deterministic Gardner material baseline."""
from math import tanh

from ..game.state import GameState


class MaterialEvaluator:
    """Bound the side-to-move material lead (pawn units) with tanh(lead / 10)."""

    def evaluate(self, state: GameState) -> float:
        """Count pawns, minors, rooks and queens at 1, 3, 5 and 9."""
        board, side, *_ = state.fen.split()
        balance = sum(weight * (board.count(piece) - board.count(piece.lower()))
                      for piece, weight in zip("PNBRQ", (1, 3, 3, 5, 9)))
        return tanh((balance if side == "w" else -balance) / 10)
