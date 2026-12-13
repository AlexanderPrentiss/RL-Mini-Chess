import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")

import torch
from torch.nn.functional import mse_loss

from neural_mcts.evaluation.neural import NeuralEvaluator
from neural_mcts.game.state import GameState
from neural_mcts.models.value import ValueMLP, load_checkpoint
from neural_mcts.search.mcts import search


def test_family_and_checkpoint(tmp_path):
    torch.manual_seed(1)
    torch.set_num_threads(1)
    for width in (16, 64, 256, 1024):
        net = ValueMLP(width)
        assert sum(p.numel() for p in net.parameters()) == width**2 + 328*width + 1
        assert net(torch.zeros(1, 13, 5, 5)).shape == (1,)
    model = ValueMLP(16)
    root = GameState()
    x = torch.stack([torch.from_numpy(s.encode()) for s in
                     [root, *(root.apply_move(m) for m in sorted(root.legal_moves()))]])
    y = torch.linspace(-.8, .8, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    initial = mse_loss(model(x), y).item()
    for _ in range(300):
        optimizer.zero_grad()
        loss = mse_loss(model(x), y)
        loss.backward()
        assert all(p.grad.isfinite().all() for p in model.parameters())
        optimizer.step()
    assert mse_loss(model(x), y).item() < initial * .01
    path = tmp_path / "model.pt"
    torch.save(dict(width=16, state_dict=model.state_dict()), path)
    loaded, _ = load_checkpoint(path)
    assert torch.equal(loaded(x), model(x))
    root = GameState()
    assert search(root, NeuralEvaluator(loaded), simulations=4).move in root.legal_moves()
