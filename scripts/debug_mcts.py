"""Inspect one real UCT decision and its root choices after each simulation."""
import argparse
import math

from neural_mcts.evaluation.material import MaterialEvaluator
from neural_mcts.evaluation.rollout import RolloutEvaluator
from neural_mcts.game.state import GameState
from neural_mcts.search.mcts import Node, search, uct_score


def main() -> None:
    """Print the actual root trace and the final decision statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fen", help="Initial Gardner FEN (default: official start)")
    parser.add_argument("--moves", nargs="*", default=[], help="Replay history from the initial FEN")
    parser.add_argument("--evaluator", choices=("material", "rollout"), default="material")
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--exploration", type=float, default=math.sqrt(2))
    args = parser.parse_args()
    state = GameState(args.fen) if args.fen else GameState()
    for move in args.moves:
        state = state.apply_move(move)
    evaluator = MaterialEvaluator() if args.evaluator == "material" else RolloutEvaluator(seed=args.seed)
    previous: dict[str, int] = {}
    trace: list[str] = []

    def observe(root: Node) -> None:
        for move, child in root.children.items():
            if child.visits != previous.get(move, 0):
                trace.append(move)
                previous[move] = child.visits
                break

    result = search(state, evaluator, simulations=args.simulations, seed=args.seed,
                    exploration=args.exploration, observe_root=observe)
    print(state.fen)
    print("Root actions in simulation order:", " ".join(trace) or "(none)")
    print("move    visits    Q(root)   UCT(next)")
    scores = {}
    for move, visits in result.visits.items():
        mean = result.values[move]
        scores[move] = uct_score(math.log(max(1, result.simulations)), mean or 0.0,
                                 visits, args.exploration)
        value = "—" if mean is None else f"{mean:.4f}"
        print(f"{move:6}  {visits:5}  {value:>9}  {scores[move]:10.4f}")
    print("Next simulation would explore:", max(scores, key=scores.__getitem__))
    print("Selected for play by visits:", result.move)


if __name__ == "__main__":
    main()
