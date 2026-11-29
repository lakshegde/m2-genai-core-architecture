"""CLI entrypoint for training and evaluating the PyTorch MNIST MLP."""

import argparse
from pathlib import Path

from m2_genai.pytorch_mnist import (
    NeuralNetwork,
    create_mnist_dataloaders,
    evaluate_model,
    save_prediction_grid,
    train_model,
)
from m2_genai.utils import get_torch_device, load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PyTorch MNIST MLP.")
    parser.add_argument("--config", type=Path, default=Path("configs/pytorch_mnist.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    device = get_torch_device()
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = create_mnist_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(cfg.get("batch_size", 20)),
        val_size=int(cfg.get("val_size", 10000)),
        seed=seed,
    )

    model = NeuralNetwork(
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        num_classes=int(cfg.get("num_classes", 10)),
    ).to(device)

    artifacts_dir = Path(cfg.get("artifacts_dir", "artifacts/pytorch_mnist"))
    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 20))

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        learning_rate=float(cfg.get("learning_rate", 0.01)),
        checkpoint_path=artifacts_dir / "best_model.pt",
    )

    result = evaluate_model(model, test_loader, device, num_classes=int(cfg.get("num_classes", 10)))
    print(f"\nTest Loss: {result.test_loss:.6f}")
    for cls, acc in result.class_accuracies.items():
        print(f"  Class {cls}: {acc:.2f}%")
    print(f"Overall Test Accuracy: {result.overall_accuracy:.2f}%")

    plot_path = save_prediction_grid(model, test_loader, device, artifacts_dir / "predictions.png")
    print(f"Saved prediction grid to {plot_path}")


if __name__ == "__main__":
    main()
