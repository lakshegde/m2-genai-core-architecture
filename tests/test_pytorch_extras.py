"""Unit tests for M2 PyTorch equivalents (Diabetes MLP and IMDB Embeddings)."""

import numpy as np
import torch

from m2_genai.pytorch_extras import (
    PyTorchEmbeddingClassifier,
    build_vocab,
    encode_texts,
    save_pytorch_embedding_pca,
    train_pytorch_diabetes,
)


def test_pytorch_diabetes_trains_and_evaluates() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(20, 8)).astype(np.float32)
    y_train = rng.integers(0, 2, size=(20,)).astype(np.float32)
    x_test = rng.normal(size=(8, 8)).astype(np.float32)
    y_test = rng.integers(0, 2, size=(8,)).astype(np.float32)

    _, acc = train_pytorch_diabetes(
        x_train, y_train, x_test, y_test, device=torch.device("cpu"), epochs=2
    )
    assert 0.0 <= acc <= 1.0


def test_pytorch_embedding_classifier_and_pca(tmp_path) -> None:
    texts = ["good movie awesome story", "bad movie awful plot"]
    vocab = build_vocab(texts, max_tokens=50)
    ids = encode_texts(texts, vocab, max_length=10)
    model = PyTorchEmbeddingClassifier(vocab_size=len(vocab), embedding_dim=16)
    logits = model(ids)
    assert logits.shape == (2, 1)

    plot = save_pytorch_embedding_pca(
        model, vocab, ["good", "bad"], tmp_path / "pt_pca.png"
    )
    assert plot.exists()
