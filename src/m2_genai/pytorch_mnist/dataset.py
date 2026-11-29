"""MNIST dataset loading and train/val/test DataLoader creation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def create_mnist_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 20,
    val_size: int = 10000,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Download MNIST and return train, validation, and test DataLoaders."""
    root = Path(data_dir)
    transform = transforms.ToTensor()

    full_train = datasets.MNIST(root=str(root), train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root=str(root), train=False, download=True, transform=transform)

    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_data, val_data = random_split(full_train, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
