"""One width-controlled family of side-to-move value networks."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from ..game.encoding import encode


class ValueMLP(nn.Module):
    """Map a batch [B,13,5,5] to a vector [B] of normalized utilities."""

    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(325, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def split_tensors(table: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the requested split once in memory using the gameplay representation."""
    rows = pq.read_table(table, columns=["fen", "value_target"],
                         filters=[("split", "=", split)]).to_pylist()
    x = torch.from_numpy(np.stack([encode(row["fen"]) for row in rows]))
    y = torch.tensor([row["value_target"] for row in rows], dtype=torch.float32)
    return x, y


def load_checkpoint(path: Path) -> tuple[ValueMLP, dict]:
    """Reload weights on CPU and expose the recorded model and data provenance."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = ValueMLP(saved["width"])
    net.load_state_dict(saved.pop("state_dict"))
    return net.eval(), saved
