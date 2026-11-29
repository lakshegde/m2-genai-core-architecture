"""CLI entrypoint for Keras Sequential, Functional, and Subclassed model experiments."""

import argparse
from pathlib import Path

from m2_genai.keras_apis.runner import run_diabetes_experiment, run_mnist_experiment
from m2_genai.utils import load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Keras API experiments (MNIST / Diabetes).")
    parser.add_argument("--config", type=Path, default=Path("configs/keras_models.yaml"))
    parser.add_argument("--dataset", choices=["mnist", "diabetes", "all"], default="all")
    parser.add_argument(
        "--api",
        choices=["sequential", "functional", "subclass", "all"],
        default="all",
        help="Keras API to run for the Diabetes dataset.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    if args.dataset in ("mnist", "all"):
        m_cfg = cfg.get("mnist", {})
        run_mnist_experiment(
            artifacts_dir=cfg.get("artifacts_dir", "artifacts/keras_apis"),
            epochs=args.epochs if args.epochs is not None else int(m_cfg.get("epochs", 10)),
            batch_size=int(m_cfg.get("batch_size", 32)),
            hidden_dim=int(m_cfg.get("hidden_dim", 512)),
            dropout=float(m_cfg.get("dropout", 0.2)),
        )

    if args.dataset in ("diabetes", "all"):
        d_cfg = cfg.get("diabetes", {})
        apis = ["sequential", "functional", "subclass"] if args.api == "all" else [args.api]
        for api in apis:
            run_diabetes_experiment(
                api=api,
                data_dir=cfg.get("data_dir", "data"),
                test_size=float(d_cfg.get("test_size", 0.3)),
                epochs=args.epochs if args.epochs is not None else int(d_cfg.get("epochs", 5)),
                batch_size=int(d_cfg.get("batch_size", 2)),
                hidden_dim=int(d_cfg.get("hidden_dim", 8)),
                seed=seed,
            )


if __name__ == "__main__":
    main()
