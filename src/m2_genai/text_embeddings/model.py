"""Keras Embedding + Dense sentiment classifier model."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_embedding_classifier(
    text_vectorization: layers.TextVectorization,
    max_tokens: int = 20000,
    embedding_dim: int = 256,
) -> keras.Model:
    """Build and compile the TextVectorization -> Embedding -> Dense classifier."""
    inputs = keras.Input(shape=(1,), dtype=tf.string, name="text_input")
    x = text_vectorization(inputs)
    x = layers.Embedding(input_dim=max_tokens, output_dim=embedding_dim, name="embedding")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(1, activation="sigmoid", name="sentiment")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="imdb_embedding_classifier")
    model.compile(optimizer="rmsprop", loss="binary_crossentropy", metrics=["accuracy"])
    return model
