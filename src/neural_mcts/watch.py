"""Watch material-guided MCTS play both sides of a Gardner game."""
import argparse
import math
import sys
import time

from .evaluation.material import MaterialEvaluator
from .game.state import GameState
from .search.mcts import search


def board_text(state: GameState) -> str:
    """Display the current board from White's side, with square coordinates."""
    pieces = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟"))
    rows = []
    for rank, row in zip("54321", state.fen.split()[0].split("/")):
        cells = []
        for token in row:
            if token.isdigit():
                cells.extend(["·"] * int(token))
            else:
                cells.append(pieces[token])
        rows.append(f"{rank}  " + " ".join(cells))
    return "\n".join([*rows, "   a b c d e"])


def main() -> None:
    """Animate a seeded self-play game in the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=16, help="Search simulations per turn")
    parser.add_argument("--seed", type=int, default=7, help="Seed for the first turn")
    parser.add_argument("--delay", type=float, default=0.6, help="Seconds between moves")
    parser.add_argument("--max-plies", type=int, default=200, help="Stop after this many half-moves")
    args = parser.parse_args()
    if args.simulations < 1 or args.max_plies < 1:
        parser.error("--simulations and --max-plies must be positive")
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")

    state = GameState()
    evaluator = MaterialEvaluator()
    for ply in range(args.max_plies + 1):
        white = state.fen.split()[1] == "w"
        side = "White" if white else "Black"
        last = f"Last move: {state.moves[-1]}" if state.moves else "Starting position"
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(f"{last}   |   Ply {ply}\n\n{board_text(state)}\n")
        if state.is_terminal():
            value = state.terminal_value()
            if value == 0:
                print("Draw.")
            else:
                winner = "White" if white == (value > 0) else "Black"
                print(f"{winner} wins.")
            return
        if ply == args.max_plies:
            print("Viewing limit reached. Game unfinished.")
            return
        print(f"{side} to move   |   Material MCTS, {args.simulations} simulations", flush=True)
        time.sleep(args.delay)
        decision = search(state, evaluator, simulations=args.simulations, seed=args.seed + ply)
        state = state.apply_move(decision.move)


if __name__ == "__main__":
    main()
