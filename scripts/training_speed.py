"""Bounded FP32 throughput check. This never writes model weights."""
import csv
import os
from pathlib import Path
from time import perf_counter
import torch
from torch.utils.data import DataLoader, TensorDataset
from neural_mcts.models.value import ValueMLP, split_tensors


def measure(data, width, batch, device, resident):
    torch.manual_seed(539)
    net = ValueMLP(width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    x, y, vx, vy = data
    vx, vy = vx.to(device), vy.to(device)
    gen = torch.Generator().manual_seed(539)
    if resident:
        x, y = x.to(device), y.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(7):
        if epoch == 2:
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
        order = torch.randperm(len(x), generator=gen)
        if resident:
            batches = ((x[i], y[i]) for i in order.to(device).split(batch))
        else:
            batches = DataLoader(TensorDataset(x, y), sampler=order.tolist(), batch_size=batch,
                                 pin_memory=True, num_workers=0)
        for a, b in batches:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(a.to(device, non_blocking=True)),
                                               b.to(device, non_blocking=True))
            loss.backward()
            opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    with torch.inference_mode():
        mse = torch.nn.functional.mse_loss(net(vx), vy).item()
    return dict(width=width, batch=batch, device=device, resident=resident,
                seconds_per_epoch=seconds/5, samples_per_second=5*len(x)/seconds,
                validation_mse_epoch7=mse,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    path = Path("data/w1/labels.parquet")
    data = (*split_tensors(path, "train"), *split_tensors(path, "validation"))
    with Path("results/desktop/training_speed.csv").open("w", newline="") as f:
        writer = None
        for width in (16, 64):
            for batch in (64, 256, 512, 1024):
                for device, resident in (("cpu", True), ("cuda", True), ("cuda", False)):
                    row = measure(data, width, batch, device, resident)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
