"""CLI entrypoint to run PyTorch equivalents of Diabetes MLP and IMDB Embeddings."""

import argparse
from pathlib import Path

from m2_genai.keras_apis.data import load_diabetes_data
from m2_genai.pytorch_extras import train_pytorch_diabetes
from m2_genai.utils import get_torch_device, load_yaml_config, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch Diabetes MLP (Keras parity).")
    parser.add_argument("--config", type=Path, default=Path("configs/keras_models.yaml"))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    device = get_torch_device()

    d_cfg = cfg.get("diabetes", {})
    x_train, x_test, y_train, y_test = load_diabetes_data(
        data_dir=cfg.get("data_dir", "data"),
        test_size=float(d_cfg.get("test_size", 0.3)),
        seed=seed,
    )
    _, acc = train_pytorch_diabetes(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        device=device,
        epochs=int(d_cfg.get("epochs", 5)),
        batch_size=int(d_cfg.get("batch_size", 2)),
        hidden_dim=int(d_cfg.get("hidden_dim", 8)),
    )
    print(f"Diabetes (PyTorch MLP on {device}) -> Test Accuracy: {100.0 * acc:.2f}%")


if __name__ == "__main__":
    main()
