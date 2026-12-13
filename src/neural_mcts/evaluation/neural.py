"""Batch-size-one CPU inference for the shared search interface."""
import torch

from ..game.state import GameState
from ..models.value import ValueMLP


class NeuralEvaluator:
    def __init__(self, model: ValueMLP):
        self.model = model.cpu().eval()

    @torch.inference_mode()
    def evaluate(self, state: GameState) -> float:
        """Score a nonterminal leaf from its player's perspective."""
        return self.model(torch.from_numpy(state.encode()).unsqueeze(0)).item()
