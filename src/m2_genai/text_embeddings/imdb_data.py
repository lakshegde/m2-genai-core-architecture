"""IMDB dataset download, train/val split, and tf.data pipeline creation."""

import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.utils import text_dataset_from_directory

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def prepare_imdb_directory(
    data_dir: str | Path = "data",
    val_split: float = 0.2,
    seed: int = 1337,
) -> Path:
    """Download, extract, and create an idempotent train/val/test split for aclImdb."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    base_dir = root / "aclImdb"
    tar_path = root / "aclImdb_v1.tar.gz"

    if not base_dir.exists():
        if not tar_path.exists():
            print(f"Downloading {IMDB_URL}...")
            urllib.request.urlretrieve(IMDB_URL, tar_path)
        print(f"Extracting {tar_path}...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=root)

    unsup_dir = base_dir / "train" / "unsup"
    if unsup_dir.exists():
        shutil.rmtree(unsup_dir)

    val_dir = base_dir / "val"
    train_dir = base_dir / "train"
    if not val_dir.exists():
        rng = random.Random(seed)
        for category in ("neg", "pos"):
            (val_dir / category).mkdir(parents=True, exist_ok=True)
            files = sorted((train_dir / category).iterdir())
            rng.shuffle(files)
            num_val = int(val_split * len(files))
            for src in files[:num_val]:
                shutil.move(str(src), str(val_dir / category / src.name))

    return base_dir


def load_imdb_datasets(
    data_dir: str | Path = "data",
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 1337,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load train, validation, and test tf.data.Datasets with (text, label) pairs."""
    base_dir = prepare_imdb_directory(data_dir=data_dir, val_split=val_split, seed=seed)

    def _load(split: str) -> tf.data.Dataset:
        ds = text_dataset_from_directory(str(base_dir / split), batch_size=batch_size)
        return ds.map(lambda x, y: (x, tf.reshape(y, (-1, 1))))

    return _load("train"), _load("val"), _load("test")
