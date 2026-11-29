"""Data loaders for Keras APIs experiments (MNIST & Diabetes)."""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DIABETES_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
)


def load_mnist_data() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load and normalize MNIST images to [0, 1]."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return (x_train / 255.0, y_train), (x_test / 255.0, y_test)


def load_diabetes_data(
    data_dir: str | Path = "data",
    test_size: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download (if needed), split, and standardize the Pima Indians Diabetes dataset."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "diabetes.csv"

    if not csv_path.exists():
        urllib.request.urlretrieve(DIABETES_URL, csv_path)

    df = pd.read_csv(csv_path, header=None)
    features = df.iloc[:, 0:8].to_numpy(dtype=np.float32)
    labels = df.iloc[:, 8].to_numpy(dtype=np.float32)

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=seed
    )
    scaler = StandardScaler().fit(x_train)
    return scaler.transform(x_train), scaler.transform(x_test), y_train, y_test
