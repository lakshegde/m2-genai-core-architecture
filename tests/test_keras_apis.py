"""Unit tests for the Keras APIs module."""

import numpy as np
import pytest

from m2_genai.keras_apis.models import build_diabetes_model, build_mnist_sequential


def test_build_mnist_sequential_output_shape() -> None:
    model = build_mnist_sequential(hidden_dim=16, dropout=0.1)
    x = np.random.rand(3, 28, 28).astype(np.float32)
    out = model(x, training=False)
    assert out.shape == (3, 10)


@pytest.mark.parametrize("api", ["sequential", "functional", "subclass"])
def test_build_diabetes_models_output_shape(api: str) -> None:
    model = build_diabetes_model(api=api, hidden_dim=8)  # type: ignore[arg-type]
    x = np.random.rand(5, 8).astype(np.float32)
    out = model(x, training=False)
    assert out.shape == (5, 1)
