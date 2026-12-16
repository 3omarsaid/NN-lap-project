# Product Requirements Document (PRD) — NeuroBenchmark Lab

## 1. Product Overview & Academic Vision

**NeuroBenchmark Lab** is an interactive, open-source empirical benchmarking platform designed to investigate **architecture-data compatibility** across two fundamental data modalities:
1. **Tabular & Mathematical Manifolds:** Evaluating Multilayer Perceptrons (MLPs) under controlled overfitting, analyzing the empirical effects of Dropout, L2 Regularization, and Early Stopping.
2. **Spatial & Vision Data:** Benchmarking fully connected MLPs against Convolutional Neural Networks (CNNs), demonstrating parameter efficiency, spatial feature extraction, and translation invariance.

The platform bridges the curriculum covered in the course lab sessions (`model_training_evaluation.ipynb` and `torchvision_and_cnn.ipynb`), providing an intuitive, interactive environment to empirically discover why certain neural architectures succeed or fail depending on the geometry and modality of the input data.

---

## 2. Core Modules & Course Curriculum Alignment

```mermaid
graph TD
    subgraph Modality_1 ["1. Tabular & Synthetic Manifold Lab"]
        M1A["1D Regression: Noisy Sine Wave (MSE Loss)"]
        M1B["2D Binary/Multiclass Classification (Moons, Gaussian Clusters)"]
        M1C["The Overfitting Benchmark: Small Noisy Data (30 samples/class)"]
        M1D["Regularization Suite: Baseline vs. Dropout vs. L2 vs. Early Stopping"]
    end

    subgraph Modality_2 ["2. Computer Vision & CNN Lab"]
        M2A["Vision Datasets: MNIST / FashionMNIST"]
        M2B["Augmentation Pipeline: torchvision.transforms.v2"]
        M2C["Architectural Benchmark: MLP vs. CNN (Parameter Count vs. Accuracy)"]
        M2D["Visual Explainability: Sample Prediction Grid (Green=Correct, Red=Wrong)"]
    end

    subgraph Platform_Core ["3. Benchmarking & Analytics Engine"]
        PC1["Data Leakage Prevention: Isolated Preprocessor Pipeline"]
        PC2["Headless Training Engine: PyTorch Loops, Generators & Callbacks"]
        PC3["Comparative Analytics: Side-by-Side Tables & Overlaid Loss Curves"]
        PC4["Portable Storage: JSON Metadata + PyTorch .pt Checkpoints + ZIP Bundles"]
    end
```

---

## 3. Detailed Functional Scope

### Module A — Tabular & Manifold Lab (Source: `model_training_evaluation.ipynb`)
- **1D Regression:** Continuous function approximation ($y = \sin(x) + \epsilon$). Visualizes actual curve vs. predicted model fit in real time.
- **2D Classification:** Non-linear decision boundaries for Two Half-Moons and Gaussian Clusters.
- **Controlled Overfitting Benchmark:**
  - Dedicated preset using small, noisy datasets ($N=30$ per class) to intentionally induce severe overfitting.
  - One-click comparative benchmarking across 4 canonical configurations:
    1. *Baseline (Overfit):* High-capacity MLP without regularization.
    2. *Dropout:* Testing dropout rates (e.g., $p = 0.3, 0.5$).
    3. *L2 Regularization:* Testing weight decay ($\lambda = 0.001, 0.01$).
    4. *Early Stopping:* Monitoring validation loss with patience and checkpoint restoration.
  - Automated Generation of a Comparative Summary Table and Overlaid Loss Curves.

### Module B — Vision & CNN Lab (Source: `torchvision_and_cnn.ipynb`)
- **Vision Data Ingestion:** Fast, CPU-friendly loading of MNIST / FashionMNIST.
- **Transforms & Augmentation:** Interactive toggles for `torchvision.transforms.v2` (Normalization, RandomRotation, RandomAffine).
- **MLP vs. CNN Architecture Benchmark:**
  - Construct fully-connected MLP (`Flatten -> Linear -> ReLU -> Linear`).
  - Construct CNN (`Conv2d -> ReLU -> MaxPool2d -> Conv2d -> ReLU -> MaxPool2d -> Linear Classifier`).
  - **Parameter Counter (`count_parameters`):** Computes learnable parameters side-by-side, proving why CNN achieves higher accuracy with a fraction of the parameter budget.
- **Visual Prediction Grid:** Displays test image samples labeled with True vs. Predicted classes, highlighted in **Green** for correct predictions and **Red** for misclassifications.

### Module C — Core Training & Evaluation Engine
- Reusable, headless PyTorch training engine yielding per-epoch metrics via a clean Python generator.
- Strict data leakage prevention: Preprocessing parameters ($\mu, \sigma$) fitted exclusively on training splits.
- Comprehensive metrics: Loss, Accuracy, Precision, Recall, F1-Score, Confusion Matrix, MSE, R².

### Module D — Experiment Store & Export
- File-based JSON storage + `.pt` model state dictionaries.
- Portable ZIP export and import for seamless demoing and persistence across ephemeral free-tier cloud sessions.

---

## 4. Non-Goals (What We Deliberately Excluded)
- Complex external databases (PostgreSQL, SQLite abstraction layers) — pure JSON files are more transparent for academic inspection.
- Drag-and-drop node builders — config forms are more reproducible and align with code writing.
- Cloud API services or separate FastAPI servers — single-process Python app ensures simplicity, zero-latency, and zero hosting costs.
