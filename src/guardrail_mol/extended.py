"""CPU-friendly experiments covering graph representation, efficiency and continual learning."""

import copy
import io
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

from guardrail_mol.data.graphs import graph
from guardrail_mol.judge import Judge
from guardrail_mol.judge.conformal import calibrate, radius

TARGETS = ("qed", "logp", "tpsa")


def dataset(records):
    """Build a graph dataset with the three benign descriptors."""
    items = []
    for record in records:
        item = graph(record.smiles)
        item.y = torch.tensor([[record.labels[t] for t in TARGETS]], dtype=torch.float32)
        items.append(item)
    return items


def encode(model, batch, mask=0.0):
    """Extract sum-pooled graph embeddings, optionally masking atom features."""
    x = batch.x
    if mask:
        x = x.masked_fill(torch.rand_like(x) < mask, 0)
    x = model.embed(x)
    for layer in model.layers:
        x = x + layer(x, batch.edge_index, batch.edge_attr).relu()
    return global_add_pool(x, batch.batch)


def update(model, items, target, center, scale, epochs, regularizer=None):
    """Optimize one property with optional continual-learning penalty."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for batch in DataLoader(items, batch_size=32, shuffle=True):
            loss = F.mse_loss(model(batch), (batch.y[:, target] - center) / scale)
            if regularizer:
                loss = loss + regularizer()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def predictions(model, items, center, scale):
    """Predict on the original descriptor scale."""
    with torch.no_grad():
        return (
            torch.cat([model(b) for b in DataLoader(items, batch_size=32)]).numpy() * scale + center
        )


def labels(items, target):
    """Extract ground-truth labels."""
    return np.array([item.y[0, target].item() for item in items])


def ssl_model(unlabeled, width, epochs):
    """Learn representations from two independently masked graph views."""
    model = Judge("GINE", width, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    for _ in range(epochs):
        for batch in DataLoader(unlabeled, batch_size=32, shuffle=True):
            if batch.num_graphs < 2:
                continue
            left, right = [F.normalize(encode(model, batch, 0.15), dim=1) for _ in range(2)]
            logits = left @ right.T / 0.2
            ids = torch.arange(len(left))
            loss = (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return model, float(np.mean(losses))


def efficiency(train, val, test, unlabeled, seed, epochs):
    """Measure label efficiency, ensemble distillation and INT8 inference."""
    torch.manual_seed(seed)
    width = 24
    representation, contrastive_loss = ssl_model(unlabeled, width, epochs)
    center, scale = labels(train, 0).mean(), labels(train, 0).std() + 1e-6
    truth = labels(test, 0)
    results = []
    for fraction in (0.01, 0.1, 1.0):
        subset = train[: max(1, int(len(train) * fraction))]
        c, s = labels(subset, 0).mean(), labels(subset, 0).std() + 1e-6
        for method in ("scratch", "ssl"):
            model = copy.deepcopy(representation) if method == "ssl" else Judge("GINE", width, 2)
            update(model, subset, 0, c, s, epochs)
            mae = np.abs(predictions(model, test, c, s) - truth).mean()
            results.append(dict(seed=seed, method=method, fraction=fraction, mae=float(mae)))
    teachers = [update(Judge("GINE", width, 2), train, 0, center, scale, epochs) for _ in range(3)]
    student = Judge("GINE", width, 2)
    student.head[-1] = nn.Linear(width, 2)
    # The two outputs represent the teacher mean and log variance.
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.001)
    for _ in range(epochs):
        for batch in DataLoader(train + unlabeled, batch_size=32, shuffle=True):
            with torch.no_grad():
                values = torch.stack([teacher(batch) for teacher in teachers])
                desired = torch.stack(
                    (values.mean(0), (values.var(0, unbiased=False) + 1e-5).log()), 1
                )
            pred = student.head(encode(student, batch))
            loss = F.mse_loss(pred, desired)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def predict_pair(model, items):
        with torch.no_grad():
            raw = torch.cat(
                [model.head(encode(model, b)) for b in DataLoader(items, batch_size=32)]
            ).numpy()
        return raw[:, 0] * scale + center, np.exp(raw[:, 1] / 2) * scale

    def teacher_pair(items):
        values = np.stack([predictions(m, items, center, scale) for m in teachers])
        return values.mean(0), values.std(0)

    quantized = torch.ao.quantization.quantize_dynamic(
        student.eval(), {nn.Linear}, dtype=torch.qint8
    )
    models = [
        ("ensemble", teachers, teacher_pair),
        ("student", [student], lambda items: predict_pair(student, items)),
        ("int8", [quantized], lambda items: predict_pair(quantized, items)),
    ]
    compression = []
    for name, models_to_store, predict in models:
        mean, std = predict(test)
        cal_mean, cal_std = predict(val)
        q = calibrate(labels(val, 0), cal_mean, cal_std, 0.1)
        buffer = io.BytesIO()
        torch.save([m.state_dict() for m in models_to_store], buffer)
        assert np.isfinite(mean).all()
        predict(test)
        start = time.perf_counter()
        for _ in range(3):
            predict(test)
        compression.append(
            dict(
                seed=seed,
                model=name,
                mae=float(np.abs(mean - truth).mean()),
                coverage=float((np.abs(mean - truth) <= radius(std, q)).mean()),
                bytes=buffer.tell(),
                latency_ms=(time.perf_counter() - start) * 1000 / 3,
            )
        )
    return results, compression, contrastive_loss


class MultiTask(Judge):
    """Shared graph encoder with one regression head per property."""

    def __init__(self):
        super().__init__("GINE", 24, 2)
        self.head = nn.Linear(24, 3)
        self.task = 0

    def forward(self, batch):
        return self.head(encode(self, batch))[:, self.task]


def continual(train, test, seed, epochs):
    """Compare sequential fine-tuning, replay, EWC and joint training."""
    stats = [(labels(train, t).mean(), labels(train, t).std() + 1e-6) for t in range(3)]
    records = []
    for method in ("naive", "replay", "ewc", "joint"):
        torch.manual_seed(seed)
        model = MultiTask()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        fisher, anchor = {}, {}
        for stage in range(3):
            tasks = (
                range(3)
                if method == "joint"
                else range(stage + 1)
                if method == "replay"
                else [stage]
            )
            for _ in range(epochs):
                for task in tasks:
                    model.task = task
                    c, s = stats[task]
                    data = (
                        train
                        if task == stage or method == "joint"
                        else train[: max(1, len(train) // 20)]
                    )
                    for batch in DataLoader(data, batch_size=32, shuffle=True):
                        loss = F.mse_loss(model(batch), (batch.y[:, task] - c) / s)
                        if method == "ewc" and fisher:
                            loss += 10 * sum(
                                (fisher[n] * (p - anchor[n]).square()).sum()
                                for n, p in model.named_parameters()
                            )
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
            if method == "ewc":
                model.task = stage
                c, s = stats[stage]
                fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
                count = 0
                for batch in DataLoader(train[:128], batch_size=1):
                    model.zero_grad()
                    F.mse_loss(model(batch), (batch.y[:, stage] - c) / s).backward()
                    for n, p in model.named_parameters():
                        if p.grad is not None:
                            fisher[n] += p.grad.detach().square()
                    count += 1
                fisher = {n: f / max(count, 1) for n, f in fisher.items()}
                anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
            for task in range(3):
                model.task = task
                c, s = stats[task]
                mae = np.abs(predictions(model, test, c, s) - labels(test, task)).mean()
                records.append(
                    dict(seed=seed, method=method, stage=stage, task=TARGETS[task], mae=float(mae))
                )
            if method == "joint":
                break
    return records
