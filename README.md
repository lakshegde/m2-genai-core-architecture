# M2: Generative AI — Core Concepts & Architecture

Modular Python codebase for **M2: Generative AI: Core Concepts & Architecture**, covering PyTorch neural networks, Keras model-building APIs, and learned text embeddings.

## Why This Project Exists & What You Learn

| Exercise | Why It Is Done | What You Learn |
|---|---|---|
| **1. PyTorch MNIST** (`pytorch_mnist`) | Understand how neural networks actually train under the hood without high-level `.fit()` abstractions. | `nn.Module` architecture, manual `zero_grad → forward → loss → backward → step` loop, `DataLoader` batching, device placement (`mps`/`cuda`/`cpu`), and per-class evaluation. |
| **2. Keras Model APIs** (`keras_apis`) | Compare the three standard Keras patterns across image and tabular tasks. | When to use **Sequential** (linear stack), **Functional** (DAG/branching topologies), and **Subclassed** (`call()` custom forward logic), plus `StandardScaler` and `.keras` serialization. |
| **3. TextVectorization & Embeddings** (`text_embeddings`) | Bridge raw text to dense vector representations before moving to Transformers. | Vocabulary adaptation (`adapt()`), integer token indexing vs. trainable `Embedding` lookup tables, and how training reshapes semantic word geometry in 2D PCA space. |

## Project Structure

```text
m2-genai-core-architecture/
├── configs/                  # YAML experiment configs
├── index.html                # Interactive study & architecture reference
├── notebooks/                # Cleaned reference notebooks (outputs stripped)
├── scripts/                  # CLI entrypoints
├── src/m2_genai/
│   ├── pytorch_mnist/        # PyTorch MLP on MNIST (dataset, model, train, evaluate)
│   ├── keras_apis/           # Keras Sequential, Functional & Subclassed APIs (MNIST + Diabetes)
│   ├── text_embeddings/      # IMDB TextVectorization, Embedding classifier & 2D PCA plots
│   └── utils/                # Config loader, CUDA/MPS/CPU device detection, seeding
└── tests/                    # Unit tests for all 3 modules
```

## Setup & Usage

```bash
uv sync

# 1. PyTorch MNIST Classifier
uv run python scripts/run_pytorch_mnist.py --config configs/pytorch_mnist.yaml

# 2. Keras Model APIs (Sequential, Functional, Subclassed)
uv run python scripts/run_keras_apis.py --config configs/keras_models.yaml --dataset diabetes

# 3. IMDB TextVectorization & Word Embeddings
uv run python scripts/run_imdb_embeddings.py --config configs/imdb_embeddings.yaml

# Lint & tests
make lint
make test
```

## Observed Local Outputs & How to Read Them

### 1. Keras Diabetes APIs (`--dataset diabetes`, 5 epochs)
- **Sequential**: Test Loss `0.5417` | Test Accuracy `71.00%`
- **Functional**: Test Loss `0.5566` | Test Accuracy `73.16%`
- **Subclass**: Test Loss `0.6015` | Test Accuracy `69.70%`
- **How to read this**: All three APIs implement the same `8 → 8 → 8 → 1` network (`153` trainable parameters) and converge to ~70–73% accuracy in 5 epochs. Differences come from random weight initialization, confirming that the API choice changes **expressiveness and code structure**, not the underlying math.

### 2. PyTorch MNIST (2-epoch smoke run on Apple Silicon `mps`)
- Epoch 1: Train Loss `1.4835` | Val Loss `1.0611` (`7.82s`)
- Epoch 2: Train Loss `0.9965` | Val Loss `0.9724` (`6.37s`)
- 2-epoch Test Accuracy: `64.33%` (run without `--epochs 2` for the full 20-epoch config)
- **How to read this**: Both training and validation loss drop together, showing the `SGD (lr=0.01)` loop is learning without overfitting. Inspecting `artifacts/pytorch_mnist/predictions.png` shows green/red predicted-vs-true labels, and per-class accuracy reveals which digits still need more epochs (e.g., `1`, `4`, `8` at epoch 2).

### 3. IMDB TextVectorization & Embeddings
- Saves `artifacts/text_embeddings/embeddings_untrained_pca.png` and `embeddings_trained_pca.png`.
- **How to read this**: Before training, sentiment words (`good`, `bad`, `awesome`, `awful`) are scattered randomly in 2D PCA space. After training on sentiment labels, positive words cluster away from negative words—demonstrating that **embeddings learn task-relevant meaning through backpropagation**.

## Datasets, Sources & Licences

| Dataset | Source & Stable Link | Licence | What Is Used |
|---|---|---|---|
| **MNIST** | [Yann LeCun MNIST](http://yann.lecun.com/exdb/mnist/) (via `torchvision` / `tf.keras.datasets`) | CC BY-SA 3.0 | 60,000 train (50k/10k split in PyTorch) + 10,000 test 28×28 images normalized to `[0, 1]`. |
| **Pima Indians Diabetes** | [Static CSV Mirror](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) (Smith et al., 1988) | Public Domain / CC0 | All 768 rows × 8 numeric features; 70/30 train/test split standardized with `StandardScaler`. |
| **IMDb Large Movie Review v1.0** | [Stanford AI Lab `aclImdb_v1.tar.gz`](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz) ([Dataset Page](https://ai.stanford.edu/~amaas/data/sentiment/)) | Non-commercial academic research | Labeled `train` (25k, split 20k/5k train/val) and `test` (25k); `train/unsup` is removed. |
