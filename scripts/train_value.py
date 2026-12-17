"""Train the configured widths with identical examples, order and validation criteria."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter
import tomllib

import torch
from torch.nn.functional import mse_loss

from neural_mcts.data.pilot import digest, read_json, write_json
from neural_mcts.models.value import ValueMLP, split_tensors


def train(width: int, seed: int, cfg: dict, data: Path, out: Path, dataset_id: str) -> None:
    """Select checkpoints by validation MSE using a fixed, independent shuffle stream."""
    start = perf_counter()
    if (out / "training.json").exists():
        previous = read_json(out / "training.json")
        if (previous["config"], previous["dataset_id"], previous["training_seed"], previous["width"]) != (
                cfg, dataset_id, seed, width):
            raise ValueError("Incompatible existing model")
        if not (out / "best.pt").exists():
            raise ValueError("Missing selected weights")
        return
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)
    device = torch.device(cfg["device"])
    x, y = (v.to(device) for v in split_tensors(data, "train"))
    vx, vy = (v.to(device) for v in split_tensors(data, "validation"))
    model = ValueMLP(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
    meta = dict(width=width, training_seed=seed, dataset_id=dataset_id,
                parameters=sum(p.numel() for p in model.parameters()), config=cfg)
    curves = []
    best = float("inf")
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            model.train()
            for idx in torch.randperm(len(x), generator=order_rng).split(cfg["batch"]):
                optimizer.zero_grad()
                loss = mse_loss(model(x[idx]), y[idx])
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation = mse_loss(model(vx), vy).item()
            training = mse_loss(model(x), y).item()
        curves.append(dict(epoch=epoch, train_mse=training, validation_mse=validation,
                           seconds=perf_counter()-start))
        snapshot = dict(**meta, epoch=epoch, validation_mse=validation, state_dict=model.state_dict())
        if epoch in {0, 1, 5, 10, 25, 50}:
            torch.save(snapshot, out / f"epoch{epoch}.pt")
        if epoch and validation < best:
            best = validation
            torch.save(snapshot, out / "best.pt")
    with (out / "curves.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=curves[0])
        writer.writeheader()
        writer.writerows(curves)
    write_json(out / "training.json", dict(**meta, seconds=perf_counter()-start, best_validation=best))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())["training"]
    if cfg["device"].startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset_id = digest(args.data / "labels.parquet")
    if dataset_id != read_json(args.data / "manifest.json")["dataset_id"]:
        raise ValueError("Dataset fingerprint mismatch")
    for seed in cfg["seeds"]:
        for width in cfg["widths"]:
            train(width, seed, cfg, args.data / "labels.parquet", args.out / f"h{width}-s{seed}", dataset_id)
