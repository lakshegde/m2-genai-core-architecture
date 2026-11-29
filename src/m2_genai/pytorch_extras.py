"""PyTorch equivalents for Keras Diabetes MLP and IMDB Embeddings."""

import re
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class DiabetesPyTorchMLP(nn.Module):
    """Three-layer PyTorch MLP (8 -> 8 -> 8 -> 1) matching Keras Diabetes models."""

    def __init__(self, hidden_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_pytorch_diabetes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 2,
    lr: float = 0.01,
    hidden_dim: int = 8,
) -> tuple[DiabetesPyTorchMLP, float]:
    """Train and evaluate the PyTorch Diabetes MLP with BCEWithLogitsLoss + SGD."""
    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = DiabetesPyTorchMLP(hidden_dim=hidden_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        xt = torch.tensor(x_test, dtype=torch.float32, device=device)
        yt = torch.tensor(y_test, dtype=torch.float32, device=device).unsqueeze(1)
        preds = (torch.sigmoid(model(xt)) >= 0.5).float()
        acc = float((preds == yt).float().mean().item())
    return model, acc


def build_vocab(texts: list[str], max_tokens: int = 20000) -> dict[str, int]:
    """Build a word-to-index vocabulary reserving 0=<PAD> and 1=<UNK>."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(re.findall(r"\b\w+\b", text.lower()))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counts.most_common(max(0, max_tokens - 2)):
        vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_length: int = 600) -> torch.Tensor:
    """Encode and pad/truncate raw texts into a (N, max_length) LongTensor."""
    arr = np.zeros((len(texts), max_length), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = re.findall(r"\b\w+\b", text.lower())[:max_length]
        for col, tok in enumerate(tokens):
            arr[row, col] = vocab.get(tok, 1)
    return torch.from_numpy(arr)


class PyTorchEmbeddingClassifier(nn.Module):
    """PyTorch equivalent of Keras TextVectorization -> Embedding -> Dense -> Sigmoid."""

    def __init__(self, vocab_size: int, embedding_dim: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(16, 1),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        pooled = embedded.mean(dim=1)
        return self.fc(pooled)


def save_pytorch_embedding_pca(
    model: PyTorchEmbeddingClassifier,
    vocab: dict[str, int],
    words: list[str],
    output_path: str | Path,
    title: str = "PyTorch Word Embeddings (2D PCA)",
    seed: int = 42,
) -> Path:
    """Project PyTorch nn.Embedding weights to 2D via PCA and save scatter plot."""
    weights = model.embedding.weight.detach().cpu().numpy()
    reduced = PCA(n_components=2, random_state=seed).fit_transform(weights)

    fig, ax = plt.subplots(figsize=(9, 6))
    for word in words:
        idx = vocab.get(word)
        if idx is None:
            continue
        x, y = reduced[idx]
        ax.scatter(x, y, s=60)
        ax.annotate(word, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=10)

    ax.set_title(title)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.3)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
