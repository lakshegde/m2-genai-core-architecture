"""Training, checkpointing, saving/loading, and evaluation runners for Keras APIs."""

from pathlib import Path

import tensorflow as tf

from .data import load_diabetes_data, load_mnist_data
from .models import KerasApiType, build_diabetes_model, build_mnist_sequential


def run_mnist_experiment(
    artifacts_dir: str | Path = "artifacts/keras_apis",
    epochs: int = 10,
    batch_size: int = 32,
    hidden_dim: int = 512,
    dropout: float = 0.2,
) -> float:
    """Train Sequential MNIST model with checkpoints, save/reload .keras model, and evaluate."""
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    model = build_mnist_sequential(hidden_dim=hidden_dim, dropout=dropout)

    out_dir = Path(artifacts_dir) / "mnist"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cp_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_dir / "cp-{epoch:04d}.weights.h5"),
        save_weights_only=True,
        verbose=1,
    )

    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        callbacks=[cp_callback],
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Original MNIST model accuracy: {100.0 * acc:.2f}% (loss={loss:.4f})")

    saved_path = out_dir / "mnist_model.keras"
    model.save(saved_path)
    loaded_model = tf.keras.models.load_model(saved_path)
    loaded_loss, loaded_acc = loaded_model.evaluate(x_test, y_test, verbose=0)
    print(f"Reloaded MNIST model accuracy: {100.0 * loaded_acc:.2f}% (loss={loaded_loss:.4f})")
    return float(loaded_acc)


def run_diabetes_experiment(
    api: KerasApiType = "sequential",
    data_dir: str | Path = "data",
    test_size: float = 0.3,
    epochs: int = 5,
    batch_size: int = 2,
    hidden_dim: int = 8,
    seed: int = 0,
) -> float:
    """Train and evaluate a Diabetes binary classifier using the chosen Keras API."""
    x_train, x_test, y_train, y_test = load_diabetes_data(
        data_dir=data_dir, test_size=test_size, seed=seed
    )
    model = build_diabetes_model(api=api, hidden_dim=hidden_dim)
    model.summary()
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=2)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Diabetes ({api}) -> Test Loss: {loss:.4f}, Test Accuracy: {100.0 * acc:.2f}%")
    return float(acc)
