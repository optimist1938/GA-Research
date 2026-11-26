"""scripts/time_models.py: the synthetic timing must time the prediction it says it times."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


class _Flow:
    """A model whose predict is wrapped by torch.no_grad(), as CliffordFlow's and DiTFlow's are."""

    def __init__(self):
        self.seen = []

    @torch.no_grad()
    def predict(self, x, cls=None, *, n_samples: int = 1, steps: int = 20):
        self.seen.append(n_samples)
        return x


class _Grid:
    def __init__(self):
        self.calls = 0

    def predict(self, x):
        self.calls += 1
        return x


def test_predict_passes_the_samples_through_a_no_grad_wrapper():
    import time_models

    flow, grid = _Flow(), _Grid()
    time_models._predict(flow, torch.zeros(2, 3), 32)
    time_models._predict(grid, torch.zeros(2, 3), 32)
    assert flow.seen == [32] and grid.calls == 1
