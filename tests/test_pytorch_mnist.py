"""Unit tests for the PyTorch MNIST module."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from m2_genai.pytorch_mnist import NeuralNetwork, evaluate_model, train_model


def test_neural_network_forward_shape() -> None:
    model = NeuralNetwork(hidden_dim=32, num_classes=10)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)


def test_train_and_evaluate_on_synthetic_data(tmp_path) -> None:
    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)

    model = NeuralNetwork(hidden_dim=16, num_classes=10)
    ckpt = tmp_path / "best.pt"
    history = train_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        epochs=2,
        learning_rate=0.01,
        checkpoint_path=ckpt,
    )

    assert len(history.train_losses) == 2
    assert len(history.val_losses) == 2
    assert ckpt.exists()

    result = evaluate_model(model, loader, torch.device("cpu"), num_classes=10)
    assert result.test_loss >= 0.0
    assert 0.0 <= result.overall_accuracy <= 100.0
