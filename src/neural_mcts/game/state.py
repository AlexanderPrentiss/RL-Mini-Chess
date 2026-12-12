"""History-preserving Gardner rules backed by Pyffish."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pyffish as rules

from .encoding import encode

VARIANT = "gardner"


@dataclass(frozen=True)
class GameState:
    """Start at a validated FEN and advance only through legal moves."""

    initial_fen: str = field(default_factory=lambda: rules.start_fen(VARIANT))
    moves: tuple[str, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        if self.initial_fen.splitlines() != [self.initial_fen]:
            raise ValueError("FEN must occupy one line")
        if rules.validate_fen(self.initial_fen, VARIANT) != rules.FEN_OK:
            raise ValueError("Invalid Gardner FEN")

    @cached_property
    def fen(self) -> str:
        """Current FEN, including rule clocks."""
        return rules.get_fen(VARIANT, self.initial_fen, list(self.moves))

    @cached_property
    def _moves(self) -> tuple[str, ...]:
        return tuple(rules.legal_moves(VARIANT, self.initial_fen, list(self.moves)))

    @cached_property
    def _outcome(self) -> float | None:
        args = VARIANT, self.initial_fen, list(self.moves)
        if not self._moves:
            score = rules.game_result(*args)
        else:
            for check in (rules.is_immediate_game_end, rules.is_optional_game_end):
                ended, score = check(*args)
                if ended:
                    break
            else:
                return 0.0 if all(rules.has_insufficient_material(*args)) else None
        return float((score > 0) - (score < 0))

    def legal_moves(self) -> list[str]:
        """Return playable UCI moves, empty after adjudication."""
        return [] if self.is_terminal() else list(self._moves)

    def apply_move(self, move: str) -> "GameState":
        """Return an independent child retaining the entire trajectory."""
        if self.is_terminal() or move not in self._moves:
            raise ValueError(f"Illegal move: {move}")
        child = object.__new__(GameState)
        object.__setattr__(child, "initial_fen", self.initial_fen)
        object.__setattr__(child, "moves", self.moves + (move,))
        return child

    def is_terminal(self) -> bool:
        """Include claimable draws, which this project always claims."""
        return self._outcome is not None

    def terminal_value(self) -> float:
        """Return exact utility from the current player's perspective."""
        if self._outcome is None:
            raise ValueError("Position is nonterminal")
        return self._outcome

    def encode(self) -> np.ndarray:
        """Return the shared (13, 5, 5) network input."""
        return encode(self.fen)
