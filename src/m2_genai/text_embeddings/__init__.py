"""NLP TextVectorization and Embedding layer pipeline for IMDB sentiment analysis."""

from .imdb_data import load_imdb_datasets, prepare_imdb_directory
from .model import build_embedding_classifier
from .vectorizer import build_text_vectorizer
from .visualize import save_embedding_pca_plot

__all__ = [
    "build_embedding_classifier",
    "build_text_vectorizer",
    "load_imdb_datasets",
    "prepare_imdb_directory",
    "save_embedding_pca_plot",
]
