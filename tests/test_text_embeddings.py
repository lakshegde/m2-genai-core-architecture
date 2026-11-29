"""Unit tests for the TextVectorization and Embedding module."""

import tensorflow as tf

from m2_genai.text_embeddings import (
    build_embedding_classifier,
    build_text_vectorizer,
    save_embedding_pca_plot,
)


def test_vectorizer_and_embedding_classifier_pipeline(tmp_path) -> None:
    texts = tf.data.Dataset.from_tensor_slices(
        [
            "good movie awesome story",
            "bad movie awful plot",
            "terrific acting nice pacing",
            "poor direction terrible ending",
        ]
    ).batch(2)

    vectorizer = build_text_vectorizer(max_tokens=50, max_length=12, text_dataset=texts)
    vocab = vectorizer.get_vocabulary()
    assert "good" in vocab
    assert "bad" in vocab

    model = build_embedding_classifier(
        text_vectorization=vectorizer,
        max_tokens=50,
        embedding_dim=16,
    )
    preds = model(tf.constant([["good movie"], ["awful plot"]]), training=False)
    assert preds.shape == (2, 1)

    plot_path = save_embedding_pca_plot(
        model=model,
        vocabulary=vocab,
        words=["good", "bad", "awesome", "awful"],
        output_path=tmp_path / "pca.png",
    )
    assert plot_path.exists()
