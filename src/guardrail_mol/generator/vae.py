"""Recurrent SELFIES variational autoencoder and latent-space baseline."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from guardrail_mol.generator import BOS, EOS, PAD, Vocabulary, batches, distribution


class VAE(nn.Module):
    """Encode variable-length token sequences and condition a GRU decoder on z."""

    def __init__(self, tokens: int, width: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(tokens, width, padding_idx=PAD)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.posterior = nn.Linear(width, 128)
        self.initial = nn.Linear(64, width)
        self.decoder = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, tokens)

    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior mean and log variance."""
        states, _ = self.encoder(self.embed(ids))
        last = ids.ne(PAD).sum(1) - 1
        return self.posterior(states[torch.arange(len(ids), device=ids.device), last]).chunk(2, -1)

    def decode(self, ids: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits conditional on a latent vector."""
        hidden, _ = self.decoder(self.embed(ids), self.initial(z).unsqueeze(0))
        return self.head(hidden)

    @torch.no_grad()
    def generate(self, z: torch.Tensor, steps: int) -> list[list[int]]:
        """Greedily decode a batch of latent vectors."""
        ids = torch.full((len(z), 1), BOS, device=z.device)
        state = self.initial(z).unsqueeze(0)
        for _ in range(steps):
            hidden, state = self.decoder(self.embed(ids[:, -1:]), state)
            action = distribution(self.head(hidden[:, 0])).logits.argmax(-1)
            ids = torch.cat((ids, action[:, None]), dim=1)
            if ids.eq(EOS).any(1).all():
                break
        return ids[:, 1:].tolist()


def fit_vae(
    train: list[str], vocab: Vocabulary, config: dict, beta: float, anneal: bool, device: str
) -> VAE:
    """Fit the VAE with a fixed or linearly annealed KL weight."""
    model = VAE(len(vocab.tokens), config["lm_width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loader = batches(train, vocab, config["train_batch"], True)
    steps = config["vae_epochs"] * len(loader)
    for epoch in range(config["vae_epochs"]):
        for index, ids in enumerate(loader):
            ids = ids.to(device)
            mu, logvar = model.encode(ids)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            logits = model.decode(ids[:, :-1], z)
            nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], ignore_index=PAD)
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
            weight = beta * (epoch * len(loader) + index + 1) / steps if anneal else beta
            opt.zero_grad()
            (nll + weight * kl).backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def evaluate_vae(model: VAE, texts: list[str], vocab: Vocabulary, steps: int, device: str) -> dict:
    """Measure exact reconstruction, KL and interpolation validity."""
    ids = next(iter(batches(texts, vocab, min(128, len(texts)), False))).to(device)
    mu, logvar = model.encode(ids)
    reconstructed = [vocab.decode(s) for s in model.generate(mu, steps)]
    originals = [vocab.decode(s[1:]) for s in ids.tolist()]
    alphas = torch.linspace(0, 1, 11, device=device)[:, None]
    interpolated = model.generate((1 - alphas) * mu[0] + alphas * mu[-1], steps)
    return {
        "reconstruction": float(np.mean([a == b for a, b in zip(reconstructed, originals)])),
        "kl": float((-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1)).mean()),
        "interpolation_validity": float(np.mean([bool(vocab.decode(s)) for s in interpolated])),
    }


@torch.no_grad()
def evolve(model: VAE, vocab: Vocabulary, predict, config: dict, device: str):
    """Yield successive populations selected only by judge score."""
    parents = torch.randn(8, 64, device=device)
    for _ in range(config["rl_steps"] + 1):
        children = parents.repeat_interleave(3, dim=0) + 0.3 * torch.randn(24, 64, device=device)
        population = torch.cat((parents, children))
        smiles = [vocab.decode(row) for row in model.generate(population, config["max_length"])]
        means, _ = predict(smiles)
        indices = np.argsort(np.nan_to_num(means, nan=-np.inf))[-len(parents) :]
        parents = population[indices.tolist()]
        yield smiles
