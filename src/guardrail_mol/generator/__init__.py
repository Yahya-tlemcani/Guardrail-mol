"""SELFIES sequence models."""

import selfies as sf
import torch
from rdkit import Chem
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.utils.data import DataLoader

PAD, BOS, EOS = 0, 1, 2


class Vocabulary:
    """Map SELFIES tokens to integer IDs and back."""

    def __init__(self, texts: list[str]) -> None:
        self.tokens = ["<pad>", "<bos>", "<eos>"] + sorted(sf.get_alphabet_from_selfies(texts))
        self.ids = {token: i for i, token in enumerate(self.tokens)}

    def encode(self, text: str) -> torch.Tensor:
        """Encode a sequence and mark boundaries."""
        return torch.tensor([BOS, *(self.ids[t] for t in sf.split_selfies(text)), EOS])

    def decode(self, sequence: list[int]) -> str:
        """Decode and canonicalize a sample, using an empty string for invalid samples."""
        tokens = []
        for token in sequence:
            if token == EOS:
                break
            if token > EOS:
                tokens.append(self.tokens[token])
        if not tokens:
            return ""
        try:
            mol = Chem.MolFromSmiles(sf.decoder("".join(tokens)))
        except sf.DecoderError:
            return ""
        return Chem.MolToSmiles(mol) if mol is not None and mol.GetNumAtoms() else ""


class LanguageModel(nn.Module):
    """Autoregressive Transformer or GRU with a token value head."""

    def __init__(self, size: int, config: dict, kind: str) -> None:
        super().__init__()
        width, depth = config["lm_width"], config["lm_depth"]
        self.kind = kind
        self.embedding = nn.Embedding(size, width, padding_idx=PAD)
        if kind == "Transformer":
            self.position = nn.Embedding(config["max_length"] + 2, width)
            layer = nn.TransformerEncoderLayer(width, config["heads"], width * 4, batch_first=True)
            self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            for block in self.body.layers:
                for parameter in block.parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
        else:
            self.body = nn.GRU(width, width, depth, batch_first=True)
        self.token_head = nn.Linear(width, size)
        self.value_head = nn.Linear(width, 1)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-token logits and the value of each prefix."""
        x = self.embedding(ids)
        if self.kind == "Transformer":
            positions = torch.arange(ids.shape[1], device=ids.device)
            x = x + self.position(positions)
            mask = positions[None, :] > positions[:, None]
            x = self.body(x, mask=mask, src_key_padding_mask=ids.eq(PAD), is_causal=True)
        else:
            x, _ = self.body(x)
        return self.token_head(x), self.value_head(x).squeeze(-1)


def matched_gru_width(reference: LanguageModel, tokens: int, depth: int) -> int:
    """Find the GRU hidden width closest to the reference parameter count."""
    reference_count = sum(parameter.numel() for parameter in reference.parameters())
    recurrent_factor = 6 * depth
    linear_factor = recurrent_factor + 2 * tokens + 1
    constant = tokens + 1
    root = (
        -linear_factor
        + (linear_factor**2 + 4 * recurrent_factor * (reference_count - constant)) ** 0.5
    ) / (2 * recurrent_factor)
    candidates = (max(1, int(root)), max(1, int(root) + 1))
    return min(
        candidates,
        key=lambda width: abs(
            recurrent_factor * width**2 + linear_factor * width + constant - reference_count
        ),
    )


def distribution(logits: torch.Tensor) -> Categorical:
    """Define the policy over SELFIES tokens and EOS at temperature one."""
    logits = logits.clone()
    logits[..., :EOS] = -1e9
    return Categorical(logits=logits)


@torch.no_grad()
def sample(
    model: LanguageModel,
    size: int,
    steps: int,
    device: str,
    log_probs: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Sample autoregressively and right-pad completed rows."""
    ids = torch.full((size, 1), BOS, device=device)
    active = torch.ones(size, dtype=torch.bool, device=device)
    for _ in range(steps):
        logits, _ = model(ids)
        policy = distribution(logits[:, -1])
        action = policy.sample()
        if log_probs is not None:
            log_probs.append(policy.log_prob(action))
        action = action.masked_fill(~active, PAD)
        ids = torch.cat((ids, action[:, None]), dim=1)
        active &= action.ne(EOS)
        if not active.any():
            break
    return ids


def batches(texts: list[str], vocab: Vocabulary, batch_size: int, shuffle: bool) -> DataLoader:
    """Construct padded SELFIES batches."""
    sequences = [vocab.encode(text) for text in texts]
    return DataLoader(
        sequences,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda rows: nn.utils.rnn.pad_sequence(rows, batch_first=True),
    )


def pretrain(
    train: list[str], val: list[str], vocab: Vocabulary, config: dict, kind: str, device: str
) -> tuple[LanguageModel, float]:
    """Train next-token prediction and calculate token-weighted validation NLL."""
    val = [text for text in val if all(token in vocab.ids for token in sf.split_selfies(text))]
    model = LanguageModel(len(vocab.tokens), config, kind).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    loader = batches(train, vocab, config["train_batch"], True)
    for _ in range(config["lm_epochs"]):
        for ids in loader:
            ids = ids.to(device)
            logits, _ = model(ids[:, :-1])
            loss = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], ignore_index=PAD)
            optim.zero_grad()
            loss.backward()
            optim.step()
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ids in batches(val, vocab, config["train_batch"], False):
            ids = ids.to(device)
            logits, _ = model(ids[:, :-1])
            total += F.cross_entropy(
                logits.transpose(1, 2), ids[:, 1:], ignore_index=PAD, reduction="sum"
            ).item()
            count += ids[:, 1:].ne(PAD).sum().item()
    return model, total / count if count else float("nan")
