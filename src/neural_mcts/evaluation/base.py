"""Structural game and evaluator contracts for alternating two-player search."""
from typing import Protocol, Self, TypeVar


class State(Protocol):
    """Terminal utility and move generation are relative to the side to move."""

    def legal_moves(self) -> list[str]: ...
    def apply_move(self, move: str) -> Self: ...
    def is_terminal(self) -> bool: ...
    def terminal_value(self) -> float: ...


S = TypeVar("S", bound=State)
S_contra = TypeVar("S_contra", bound=State, contravariant=True)


class Evaluator(Protocol[S_contra]):
    """Supply a finite side-to-move utility for a nonterminal state."""

    def evaluate(self, state: S_contra) -> float: ...
