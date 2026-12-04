"""Masked PPO with GAE and a sampled per-token reference KL penalty."""

import torch

from guardrail_mol.generator import PAD, LanguageModel, distribution


def statistics(model: LanguageModel, ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return action log probabilities, prefix values, and entropies."""
    logits, values = model(ids[:, :-1])
    dist = distribution(logits)
    return dist.log_prob(ids[:, 1:]), values, dist.entropy()


def advantages(
    values: torch.Tensor, rewards: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Compute GAE with zero bootstrap after the last sampled action."""
    result = torch.zeros_like(values)
    future = torch.zeros_like(values[:, 0])
    next_value = torch.zeros_like(future)
    for pos in reversed(range(values.shape[1])):
        future = (
            rewards[:, pos] + gamma * next_value - values[:, pos] + gamma * lam * future
        ) * mask[:, pos]
        result[:, pos] = future
        next_value = values[:, pos] * mask[:, pos]
    return result


def update(
    model: LanguageModel,
    reference: LanguageModel,
    opt: torch.optim.Optimizer,
    ids: torch.Tensor,
    terminal: torch.Tensor,
    config: dict,
    rollout_logp: torch.Tensor | None = None,
) -> float:
    """Apply PPO updates with matched rollout masks and dropout disabled."""
    model.eval()
    mask = ids[:, 1:].ne(PAD)
    with torch.no_grad():
        old, values, _ = statistics(model, ids)
        if rollout_logp is not None:
            torch.testing.assert_close(old[mask], rollout_logp[mask], atol=2e-4, rtol=2e-4)
            old = rollout_logp
        fixed, _, _ = statistics(reference, ids)
        kl = (old - fixed).masked_fill(~mask, 0)
        shaped = -config["kl"] * kl
        shaped.scatter_add_(1, (mask.sum(1) - 1)[:, None], terminal[:, None])
        raw = advantages(values, shaped, mask, config["gamma"], config["gae"])
        returns = (raw + values)[mask]
        adv = raw[mask]
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    for epoch in range(config["ppo_epochs"]):
        logp, value, entropy = statistics(model, ids)
        ratio = (logp[mask] - old[mask]).exp()
        if epoch == 0:
            torch.testing.assert_close(ratio.detach(), torch.ones_like(ratio), atol=3e-4, rtol=3e-4)
        clipped = ratio.clamp(1 - config["clip"], 1 + config["clip"])
        loss = (
            -torch.minimum(ratio * adv, clipped * adv).mean()
            + 0.5 * (value[mask] - returns).square().mean()
            - config["entropy"] * entropy[mask].mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return kl[mask].mean().item()
