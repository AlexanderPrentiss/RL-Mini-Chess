"""Ordered parallel engine jobs. One UCI process per worker, one writer."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.util import Finalize
import os
from time import perf_counter
from ..game.engine import ReferenceEngine
from ..game.state import GameState
import random


def init():
    global engine
    engine = ReferenceEngine()
    Finalize(None, engine.close, exitpriority=10)


@contextmanager
def pool():
    """Avoid inheriting UCI descriptors or reader threads."""
    count = int(os.getenv("GARDNER_WORKERS", "1"))
    if not 1 <= count <= 4:
        raise ValueError("Choose 1 to 4 workers")
    if count == 1:
        yield None
    else:
        with ProcessPoolExecutor(count, mp_context=get_context("spawn"), initializer=init) as jobs:
            yield jobs


def trajectory(args):
    cfg, seed, policy = args
    rng = random.Random(seed)
    state = GameState()
    path = [state]
    while len(state.moves) < cfg["max_plies"] and not state.is_terminal():
        if rng.random() < cfg["random_probability"][policy]:
            move = rng.choice(sorted(state.legal_moves()))
        else:
            move = engine.evaluate(state, cfg["generation_nodes"][policy]).bestmove
        state = state.apply_move(move)
        path.append(state)
    state.is_terminal()
    return path


def label_batch(args):
    """Reuse validated prefixes instead of replaying the whole game per row."""
    from .pilot import score, states
    rows, nodes, tau = args
    result = []
    for row, state in states(rows):
        start = perf_counter()
        result.append(row | score(state, engine, nodes, tau) | dict(
            engine_version=engine.version, label_seconds=perf_counter()-start))
    return result


def action(args):
    from .pilot import score
    return score(args[0], engine, *args[1:])
