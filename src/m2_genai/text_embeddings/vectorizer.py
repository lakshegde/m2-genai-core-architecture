"""Keras TextVectorization builder and vocabulary adapter."""

import tensorflow as tf
from tensorflow.keras import layers


def build_text_vectorizer(
    max_tokens: int = 20000,
    max_length: int = 600,
    text_dataset: tf.data.Dataset | None = None,
) -> layers.TextVectorization:
    """Create a TextVectorization layer and optionally adapt it to a text dataset."""
    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=max_length,
    )
    if text_dataset is not None:
        vectorizer.adapt(text_dataset)
    return vectorizer
