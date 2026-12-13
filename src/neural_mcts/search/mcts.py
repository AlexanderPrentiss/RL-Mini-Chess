"""Value-only UCT with one fresh tree per decision."""
from collections.abc import Callable
from dataclasses import dataclass, field
import math
from random import Random
from time import perf_counter
from typing import Generic

from ..evaluation.base import Evaluator, S


def uct_score(parent_log_visits: float, root_side_mean: float, visits: int,
              exploration: float) -> float:
    """Parent-side score. Unvisited moves have expansion priority."""
    if visits == 0:
        return math.inf
    return root_side_mean + exploration * math.sqrt(parent_log_visits / visits)


@dataclass
class Node(Generic[S]):
    """Statistics are always in this node's side-to-move perspective."""

    state: S
    unvisited: list[str]
    visits: int = 0
    total: float = 0.0
    children: dict[str, "Node[S]"] = field(default_factory=dict)

    @classmethod
    def create(cls, state: S, rng: Random) -> "Node[S]":
        """Seed the expansion order independently of backend move ordering."""
        moves = [] if state.is_terminal() else sorted(state.legal_moves())
        rng.shuffle(moves)
        return cls(state, moves)

    def select(self, exploration: float) -> "Node[S]":
        """Select a visited child by parent-side UCT, breaking ties by insertion."""
        log_visits = math.log(self.visits)
        return max(self.children.values(), key=lambda child: uct_score(
            log_visits, -child.total / child.visits, child.visits, exploration
        ))


@dataclass(frozen=True)
class SearchResult:
    """Root-side mean utilities are absent for unvisited moves. Times are seconds."""

    move: str
    simulations: int
    expanded_nodes: int
    visits: dict[str, int]
    values: dict[str, float | None]
    elapsed_seconds: float
    overshoot_seconds: float
    evaluator_calls: int
    evaluator_seconds: float
    terminal_evaluations: int


def search(state: S, evaluator: Evaluator[S], *, simulations: int | None = None,
           seconds: float | None = None, seed: int = 0,
           exploration: float = math.sqrt(2),
           observe_root: Callable[[Node[S]], None] | None = None) -> SearchResult:
    """Choose by visit count. Optional read-only observers see the root after each backup."""
    if (simulations is None) == (seconds is None):
        raise ValueError("Supply exactly one search budget")
    if simulations is not None and (type(simulations) is not int or simulations < 0):
        raise ValueError("Simulation budget must be a nonnegative integer")
    if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Time budget must be finite and nonnegative")
    if not math.isfinite(exploration) or exploration < 0:
        raise ValueError("Exploration must be finite and nonnegative")

    start = perf_counter()
    rng = Random(seed)
    root = Node.create(state, rng)
    if not root.unvisited:
        raise ValueError("Search requires a playable nonterminal root")
    order = list(reversed(root.unvisited))
    expanded = calls = terminals = 0
    evaluator_seconds = 0.0
    while ((simulations is None or root.visits < simulations)
           and (seconds is None or perf_counter() - start < seconds)):
        node = root
        path = [root]
        while not node.unvisited and node.children:
            node = node.select(exploration)
            path.append(node)
        if node.unvisited:
            action = node.unvisited.pop()
            child = Node.create(node.state.apply_move(action), rng)
            node.children[action] = child
            expanded += 1
            node = child
            path.append(node)

        if node.state.is_terminal():
            value = node.state.terminal_value()
            terminals += 1
        else:
            before = perf_counter()
            value = evaluator.evaluate(node.state)
            evaluator_seconds += perf_counter() - before
            calls += 1
        if not -1 <= value <= 1:
            raise ValueError("Leaf utility must be in [-1, 1]")
        for ancestor in reversed(path):
            ancestor.visits += 1
            ancestor.total += value
            value = -value
        if observe_root is not None:
            observe_root(root)

    visits = {action: 0 for action in order}
    values: dict[str, float | None] = dict.fromkeys(order)
    for action, child in root.children.items():
        visits[action] = child.visits
        values[action] = -child.total / child.visits
    chosen = max(order, key=visits.__getitem__)
    elapsed = perf_counter() - start
    overshoot = max(0.0, elapsed - seconds) if seconds is not None else 0.0
    return SearchResult(chosen, root.visits, expanded, visits, values, elapsed,
                        overshoot, calls, evaluator_seconds, terminals)
