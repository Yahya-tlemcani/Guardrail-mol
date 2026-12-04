import copy

import numpy as np
import torch

from guardrail_mol.generator import LanguageModel
from guardrail_mol.oracle import Oracle
from guardrail_mol.rl.ppo import advantages, update
from guardrail_mol.rl.rewards import reward


def test_reward_oracle_isolation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Reward accessed the oracle")

    monkeypatch.setattr(Oracle, "__call__", forbidden)
    values = np.array([0.8, 0.7, np.nan])
    std = np.array([0.1, 0.2, np.nan])
    similarity = np.array([0.9, 0.9, np.nan])
    for regime in ("R0", "R1", "R2"):
        result = reward(values, std, similarity, regime, 1, 1, 0.3, 0.5, 0)
        assert result[0] > 0
        assert result[-1] == 0


def test_ppo_first_ratio_and_padding():
    config = dict(
        lm_width=8,
        lm_depth=1,
        max_length=5,
        heads=2,
        kl=0.1,
        gamma=1,
        gae=0.95,
        ppo_epochs=2,
        clip=0.2,
        entropy=0.01,
    )
    model = LanguageModel(5, config, "Transformer")
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.tensor([[1, 3, 2, 0], [1, 3, 4, 2]])
    assert update(model, reference, opt, ids, torch.ones(2), config) == 0
    mask = ids[:, 1:].ne(0)
    result = advantages(torch.zeros(2, 3), torch.ones(2, 3), mask, 1, 1)
    torch.testing.assert_close(result, torch.tensor([[2.0, 1.0, 0.0], [3.0, 2.0, 1.0]]))
