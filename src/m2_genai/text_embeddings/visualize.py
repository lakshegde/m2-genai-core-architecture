"""2D PCA visualization of learned vs. untrained word embeddings."""

from pathlib import Path

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_embedding_pca_plot(
    model: keras.Model,
    vocabulary: list[str],
    words: list[str],
    output_path: str | Path,
    title: str = "2D PCA Projection of Word Embeddings",
    seed: int = 42,
) -> Path:
    """Project the embedding matrix to 2D via PCA and save a labeled scatter plot."""
    weights: np.ndarray = model.get_layer("embedding").get_weights()[0]
    pca = PCA(n_components=2, random_state=seed)
    reduced = pca.fit_transform(weights)

    vocab_index = {word: idx for idx, word in enumerate(vocabulary)}

    fig, ax = plt.subplots(figsize=(10, 7))
    plotted = 0
    for word in words:
        if not word or word not in vocab_index:
            continue
        x, y = reduced[vocab_index[word]]
        ax.scatter(x, y, s=60)
        ax.annotate(word, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=11)
        plotted += 1

    ax.set_title(f"{title} ({plotted} words)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.3)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
