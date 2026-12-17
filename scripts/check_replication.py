"""Verify matched fixed-work decisions, intentionally excluding timing fields."""
from pathlib import Path
import pandas as pd


def compare(run: Path, replica: Path) -> None:
    columns = ["chosen_move", "regret", "action_scores", "rollout_truncations",
               "completed_simulations", "evaluator_calls", "terminal_evaluations"]
    serial = pd.read_csv(run / "simulations.csv", index_col="trial_key")
    parallel = pd.concat([pd.read_csv(replica / f"quality-{i}-of-2.csv", index_col="trial_key")
                          for i in range(2)])
    assert serial.index.is_unique and parallel.index.is_unique
    pd.testing.assert_frame_equal(serial[columns].sort_index(), parallel[columns].sort_index(),
                                  check_exact=True)
    print(f"Replicated {len(serial)} decisions including all action scores.")


if __name__ == "__main__":
    compare(Path("results/desktop"), Path("results/replicate"))
