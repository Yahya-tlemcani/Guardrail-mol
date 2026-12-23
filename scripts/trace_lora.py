"""Measure low-rank adaptation of a small synthetic trace language model on CPU."""

import argparse
import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from guardrail_mol.utils import seed_all


class TraceLM(nn.Module):
    """Causal Transformer for a deliberately small tool-trace vocabulary."""

    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32)
        self.position = nn.Embedding(32, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, dropout=0)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.head = nn.Linear(32, vocab_size)

    def forward(self, tokens):
        length = tokens.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        hidden = self.embedding(tokens) + self.position(torch.arange(length))
        return self.head(self.encoder(hidden, mask=mask))


class LowRankHead(nn.Module):
    """Trainable rank-four update to a frozen output projection."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 4, bias=False)
        self.up = nn.Linear(4, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def tokens(text):
    return re.findall(r"[a-z_]+|[0-9]+", text.lower())


def experiment(seed):
    seed_all(seed)
    prompts = [
        "measure qed",
        "predict property",
        "estimate descriptor",
        "calculate qed",
        "search reference",
        "find article",
        "retrieve literature",
        "look up evidence",
    ]
    actions = ["predict_judge", "check_oracle", "search_literature"]
    pretraining = [
        f"request {p} response {actions[0] if i < 4 else actions[2]}" for i, p in enumerate(prompts)
    ]
    training = [
        f"request {p} response {actions[1] if i < 3 else actions[2]}"
        for i, p in enumerate(prompts)
        if i not in (3, 7)
    ]
    evaluation = [
        ("request calculate qed response", actions[1]),
        ("request look up evidence response", actions[2]),
    ]
    words = sorted(set(sum([tokens(t) for t in pretraining + training], [])))
    vocab = {word: i + 1 for i, word in enumerate(words)}

    def encode(text):
        return [vocab[t] for t in tokens(text)]

    def optimize(model, corpus, epochs, lr):
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        for _ in range(epochs):
            for example in corpus:
                ids = torch.tensor([encode(example)])
                logits = model(ids[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, len(vocab) + 1), ids[:, 1:].flatten())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def score(model):
        with torch.no_grad():
            return sum(
                model(torch.tensor([encode(p)]))[0, -1].argmax().item() == vocab[a]
                for p, a in evaluation
            ) / len(evaluation)

    model = TraceLM(len(vocab) + 1)
    optimize(model, pretraining, 35, 0.005)
    before = score(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.head = LowRankHead(model.head)
    count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimize(model, training, 45, 0.01)
    return dict(
        seed=seed,
        before=before,
        after=score(model),
        parameters=count,
        trainable=trainable,
        adapter_bytes=trainable * 4,
        evaluation_cases=len(evaluation),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/defense/trace_lora.json"))
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [experiment(seed) for seed in ([11] if args.fast else [11, 22, 33])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
