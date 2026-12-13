"""Frozen-checkpoint value error and warmed single-board network forward latency."""
from time import perf_counter_ns

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import torch

from pilot_io import append_trials, arguments, inputs
from neural_mcts.models.value import load_checkpoint, split_tensors


def main() -> None:
    args = arguments(__doc__)
    meta, _, paths = inputs(args)
    x, y = split_tensors(args.data / "labels.parquet", "test")
    identities = pq.read_table(args.data/"labels.parquet", columns=["position_id","game_id","side_to_move"],
                               filters=[("split","=","test")]).to_pandas()
    folder = args.out/"heldout"
    folder.mkdir(exist_ok=True)
    curves = [pd.read_csv(path.parent/"curves.csv").assign(model=name.removesuffix("-best"))
              for name,path in paths.items() if name.endswith("-best")]
    pd.concat(curves, ignore_index=True).to_csv(args.out/"training_curves.csv",index=False)
    with append_trials(args.out / "accuracy.csv") as (done, save), torch.inference_mode():
        for name, path in paths.items():
            predictions = folder/f"{name}.csv"
            if name in done and predictions.exists():
                continue
            model, record = load_checkpoint(path)
            if record["dataset_id"] != meta["dataset_id"]:
                raise ValueError("Checkpoint dataset mismatch")
            pred = model(x)
            temp = predictions.with_suffix(".tmp")
            identities.assign(target=y.numpy(), prediction=pred.numpy()).to_csv(temp,index=False)
            temp.replace(predictions)
            if name in done:
                continue
            model(x[:1])
            timings = []
            for i in range(200):
                board = x[i % len(x)].unsqueeze(0)
                start = perf_counter_ns()
                model(board).item()
                timings.append((perf_counter_ns()-start)/1000)
            neutral = lambda v: torch.where(v.abs() <= .05, 0, v.sign())
            save(name, dict(checkpoint=name, width=record["width"], parameters=record["parameters"],
                 epoch=record["epoch"], validation_mse=record["validation_mse"], n=len(x),
                 mse=(pred-y).square().mean().item(), mae=(pred-y).abs().mean().item(),
                 sign_accuracy=(neutral(pred)==neutral(y)).float().mean().item(),
                 inference_us=float(np.median(timings)), inference_p90_us=float(np.quantile(timings,.9))))


if __name__ == "__main__":
    main()
