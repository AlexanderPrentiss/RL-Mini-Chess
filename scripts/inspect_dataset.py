"""Verify the frozen value and reference splits and summarize teacher reliability."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from neural_mcts.data.pilot import digest, read_json, records, write_json
from neural_mcts.game.encoding import encode


def inspect(folder: Path) -> dict:
    """Check the actual tensors and compare paired training labels at two budgets."""
    manifest = read_json(folder / "manifest.json")
    rows = records(folder / "positions.jsonl")
    df = pd.read_parquet(folder / "labels.parquet")
    assert digest(folder / "labels.parquet") == manifest["dataset_id"]
    assert digest(folder / "positions.jsonl") == manifest["raw_sha256"]
    assert len({encode(r["fen"]).tobytes() for r in rows}) == len(rows)
    assert pd.DataFrame(rows).groupby("game_id").split.nunique().max() == 1
    assert df.position_id.is_unique and df.value_target.between(-1, 1).all()
    assert set(df.position_id) == {r["position_id"] for r in rows if r["split"] in ("train","validation","test")}
    df["phase"] = pd.cut(df.ply, [-1, 12, 30, np.inf], labels=["early", "middle", "late"])
    df["saturated"] = df.value_target.abs() >= .95
    df["bounded"] = df.bound.notna()
    groups = df.groupby(["generation_policy","phase"], observed=True).agg(
        count=("ply","size"), mean=("value_target","mean"), sd=("value_target","std"),
        saturated=("saturated","sum"), terminal=("is_terminal","sum"), bounded=("bounded","sum"))
    groups.to_csv(folder / "label_distributions.csv")
    high = pd.DataFrame(records(folder / "quality.jsonl")).set_index("position_id")
    low = df.set_index("position_id").loc[high.index]
    assert low.split.eq("train").all()
    diff = (low.value_target - high.value_target).abs()
    logical = [{k:v for k,v in row.items() if k != "label_seconds"} for row in records(folder/"labels.jsonl")]
    label_id = sha256(json.dumps(logical, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    return dict(logical_label_id=label_id, counts=manifest["splits"], games=df.groupby("split").game_id.nunique().to_dict(),
                policies=df.generation_policy.value_counts().to_dict(),
                labels=df.score_type.value_counts().to_dict(), bounded=int(df.bounded.sum()),
                saturated=int(df.saturated.sum()), mean=float(df.value_target.mean()),
                signs=df.value_target.map(np.sign).value_counts().to_dict(),
                quality_n=len(high), quality_mae=float(diff.mean()), quality_median=float(diff.median()),
                quality_p90=float(diff.quantile(.9)), quality_seconds=float(high.label_seconds.sum()),
                quality_sign_changes=int((np.sign(high.value_target)!=np.sign(low.value_target)).sum()),
                quality_bounded_low=int(low.bounded.sum()), quality_bounded_high=int(high.bound.notna().sum()),
                nodes=int(df.label_nodes_actual.sum()), label_seconds=float(df.label_seconds.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    folder = parser.parse_args().data
    write_json(folder / "diagnostics.json", inspect(folder))
