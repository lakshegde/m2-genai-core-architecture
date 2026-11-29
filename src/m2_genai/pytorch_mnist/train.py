"""Training and validation loop for PyTorch MNIST."""

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainHistory:
    """Epoch-level training and validation loss history."""

    train_losses: list[float]
    val_losses: list[float]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    learning_rate: float = 0.01,
    checkpoint_path: str | Path | None = None,
) -> TrainHistory:
    """Train the model with SGD + CrossEntropyLoss and optionally save the best checkpoint."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    history = TrainHistory(train_losses=[], val_losses=[])
    best_val_loss = float("inf")

    for epoch in range(epochs):
        start = time.time()
        model.train()
        running_train_loss = 0.0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * data.size(0)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                running_val_loss += loss.item() * data.size(0)

        train_loss = running_train_loss / len(train_loader.dataset)
        val_loss = running_val_loss / len(val_loader.dataset)
        history.train_losses.append(train_loss)
        history.val_losses.append(val_loss)

        elapsed = time.time() - start
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {elapsed:.2f}s"
        )

        if checkpoint_path and val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = Path(checkpoint_path)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt)

    return history
