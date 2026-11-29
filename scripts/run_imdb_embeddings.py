"""CLI entrypoint for IMDB TextVectorization & Embedding training and PCA visualization."""

import argparse
from pathlib import Path

from tensorflow import keras

from m2_genai.text_embeddings import (
    build_embedding_classifier,
    build_text_vectorizer,
    load_imdb_datasets,
    save_embedding_pca_plot,
)
from m2_genai.utils import load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IMDB TextVectorization + Embedding model.")
    parser.add_argument("--config", type=Path, default=Path("configs/imdb_embeddings.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    train_ds, val_ds, test_ds = load_imdb_datasets(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(cfg.get("batch_size", 32)),
        val_split=float(cfg.get("val_split", 0.2)),
        seed=seed,
    )

    max_tokens = int(cfg.get("max_tokens", 20000))
    max_length = int(cfg.get("max_length", 600))
    embedding_dim = int(cfg.get("embedding_dim", 256))

    text_only_train_ds = train_ds.map(lambda x, _y: x)
    vectorizer = build_text_vectorizer(
        max_tokens=max_tokens,
        max_length=max_length,
        text_dataset=text_only_train_ds,
    )
    vocab = vectorizer.get_vocabulary()
    print(f"Adapted TextVectorization vocabulary size: {len(vocab)}")

    model = build_embedding_classifier(
        text_vectorization=vectorizer,
        max_tokens=max_tokens,
        embedding_dim=embedding_dim,
    )
    model.summary()

    artifacts_dir = Path(cfg.get("artifacts_dir", "artifacts/text_embeddings"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    test_words = list(cfg.get("test_words", ["good", "bad", "awesome", "awful"]))

    untrained_plot = save_embedding_pca_plot(
        model=model,
        vocabulary=vocab,
        words=test_words,
        output_path=artifacts_dir / "embeddings_untrained_pca.png",
        title="Untrained Word Embeddings (2D PCA)",
        seed=seed,
    )
    print(f"Saved untrained embedding plot to {untrained_plot}")

    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 20))
    ckpt_path = artifacts_dir / "imdb_embedding_best.keras"
    callbacks = [keras.callbacks.ModelCheckpoint(str(ckpt_path), save_best_only=True)]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {100.0 * test_acc:.2f}%")

    trained_plot = save_embedding_pca_plot(
        model=model,
        vocabulary=vocab,
        words=test_words,
        output_path=artifacts_dir / "embeddings_trained_pca.png",
        title="Trained Word Embeddings (2D PCA)",
        seed=seed,
    )
    print(f"Saved trained embedding plot to {trained_plot}")


if __name__ == "__main__":
    main()
