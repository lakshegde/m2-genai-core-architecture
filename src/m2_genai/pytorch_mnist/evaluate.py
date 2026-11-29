"""Evaluation and prediction visualization for PyTorch MNIST."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class EvaluationResult:
    """Test loss, overall accuracy, and per-class accuracy."""

    test_loss: float
    overall_accuracy: float
    class_accuracies: dict[int, float]


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> EvaluationResult:
    """Evaluate model on the test set and compute per-class accuracies."""
    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0
    class_correct = [0.0] * num_classes
    class_total = [0.0] * num_classes

    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0)
            _, pred = torch.max(output, 1)
            correct = pred.eq(target)

            for idx in range(target.size(0)):
                label = int(target[idx].item())
                class_correct[label] += float(correct[idx].item())
                class_total[label] += 1.0

    avg_loss = test_loss / len(test_loader.dataset)
    overall_acc = 100.0 * sum(class_correct) / max(sum(class_total), 1.0)
    per_class = {
        c: (100.0 * class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0)
        for c in range(num_classes)
    }
    return EvaluationResult(
        test_loss=avg_loss,
        overall_accuracy=overall_acc,
        class_accuracies=per_class,
    )


def save_prediction_grid(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_path: str | Path,
    max_images: int = 20,
) -> Path:
    """Save a grid of sample test images with predicted vs. ground-truth labels."""
    images, labels = next(iter(test_loader))
    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(images.to(device)), dim=1).cpu().numpy()

    imgs = images.numpy()
    count = min(max_images, len(imgs))
    cols = 10
    rows = max(1, (count + cols - 1) // cols)

    fig = plt.figure(figsize=(20, 2.5 * rows))
    for idx in range(count):
        ax = fig.add_subplot(rows, cols, idx + 1, xticks=[], yticks=[])
        ax.imshow(np.squeeze(imgs[idx]), cmap="gray")
        pred_label = int(preds[idx])
        true_label = int(labels[idx].item())
        color = "green" if pred_label == true_label else "red"
        ax.set_title(f"{pred_label} ({true_label})", color=color)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
