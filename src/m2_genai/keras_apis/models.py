"""Keras Sequential, Functional, and Subclassed model builders."""

from typing import Literal

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

KerasApiType = Literal["sequential", "functional", "subclass"]


def build_mnist_sequential(hidden_dim: int = 512, dropout: float = 0.2) -> keras.Model:
    """Build and compile a Sequential MLP for MNIST."""
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28)),
            layers.Flatten(),
            layers.Dense(hidden_dim, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(10, activation="softmax"),
        ],
        name="mnist_sequential",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_diabetes_sequential(hidden_dim: int = 8) -> keras.Model:
    """Build a Sequential binary classifier for the 8-feature Diabetes dataset."""
    model = keras.Sequential(
        [
            layers.Input(shape=(8,)),
            layers.Dense(hidden_dim, activation="relu"),
            layers.Dense(hidden_dim, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="diabetes_sequential",
    )
    return model


def build_diabetes_functional(hidden_dim: int = 8) -> keras.Model:
    """Build a Functional API binary classifier for the 8-feature Diabetes dataset."""
    inputs = keras.Input(shape=(8,), name="features")
    x = layers.Dense(hidden_dim, activation="relu", name="hidden1")(inputs)
    x = layers.Dense(hidden_dim, activation="relu", name="hidden2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="diabetes_functional")


class DiabetesSubclassedModel(tf.keras.Model):
    """Subclassed tf.keras.Model binary classifier for the Diabetes dataset."""

    def __init__(self, hidden_dim: int = 8) -> None:
        super().__init__(name="diabetes_subclassed")
        self.dense1 = layers.Dense(hidden_dim, activation="relu")
        self.dense2 = layers.Dense(hidden_dim, activation="relu")
        self.dense3 = layers.Dense(1, activation="sigmoid")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.dense3(x)


def build_diabetes_model(api: KerasApiType = "sequential", hidden_dim: int = 8) -> keras.Model:
    """Factory returning a compiled Diabetes model for the requested Keras API."""
    if api == "sequential":
        model = build_diabetes_sequential(hidden_dim=hidden_dim)
    elif api == "functional":
        model = build_diabetes_functional(hidden_dim=hidden_dim)
    elif api == "subclass":
        model = DiabetesSubclassedModel(hidden_dim=hidden_dim)
        model.build(input_shape=(None, 8))
    else:
        raise ValueError(
            f"Unsupported Keras API '{api}'. Choose sequential, functional, or subclass."
        )

    model.compile(loss="binary_crossentropy", optimizer="sgd", metrics=["accuracy"])
    return model
