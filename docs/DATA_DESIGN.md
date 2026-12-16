# Data Design, Preprocessing & Vision Ingestion — NeuroBenchmark Lab

## 1. Supported Datasets & Modalities

| Modality | Dataset Name | Dimension / Shape | Target / Task | Key Educational Purpose |
|---|---|:---:|:---:|---|
| **1D Tabular** | **Sine Wave Regression** | $1 \text{ feature } (N, 1)$ | Continuous $y = \sin(x) + \epsilon$ | Regression loss (`MSELoss`), continuous function approximation, non-linear activation requirements. |
| **2D Tabular** | **Two Half-Moons** | $2 \text{ features } (N, 2)$ | Binary Classification | Classic non-linear manifold; 2D decision boundary visualization. |
| **2D Tabular** | **Concentric Circles** | $2 \text{ features } (N, 2)$ | Binary Classification | Demonstrates why single linear layers fail; radial space partitioning via hidden layers. |
| **2D Tabular** | **Small Noisy Clusters** | $2 \text{ features } (30/\text{class})$ | Binary Classification | **The Overfitting Benchmark:** Tiny sample size ($N=60$ total) with high noise to induce extreme overfitting and benchmark regularization fixes. |
| **Multivariate** | **Iris Plants** | $4 \text{ features } (N, 4)$ | Multiclass (3 classes) | Canonical real benchmark; PCA 2D projection for boundary visualization. |
| **Multivariate** | **Breast Cancer** | $30 \text{ features } (N, 30)$ | Binary Imbalanced | Class imbalance detection; precision, recall, and PR-AUC versus raw accuracy. |
| **Vision (Spatial)** | **MNIST** | $(N, 1, 28, 28)$ | 10 Digits ($0 \dots 9$) | Architectural benchmark: **MLP vs. CNN**; parameter efficiency; convolution and pooling mechanics. |
| **Vision (Spatial)** | **FashionMNIST** | $(N, 1, 28, 28)$ | 10 Clothing Classes | More challenging vision benchmark than MNIST; evaluating spatial feature learning. |

---

## 2. Preprocessing & Leakage-Free Pipeline

### 2.1 Tabular Data Leakage Protection
For tabular and synthetic features, data leakage is prevented **by design** using the `Preprocessor` class:
- `Preprocessor.fit(X_train)`: Computes $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ strictly from the training partition.
- `Preprocessor.transform(X_val)` / `transform(X_test)`: Applies fitted training statistics without re-estimating them.
- Target scaler inverse transforms regression outputs back to native units for metric calculation and inference.

### 2.2 Vision Ingestion & Augmentation (`torchvision.transforms.v2`)
In computer vision, data transforms are split into deterministic normalization and stochastic data augmentation:

```python
from torchvision.transforms import v2

# Base evaluation transform (applied to validation and test sets)
test_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.1307], std=[0.3081])  # MNIST standard statistics
])

# Training transform with optional augmentation
train_transform_augmented = v2.Compose([
    v2.ToImage(),
    v2.RandomRotation(degrees=15),
    v2.RandomAffine(degrees=0, translate=(0.08, 0.08)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.1307], std=[0.3081])
])
```

---

## 3. Data Splitting & Partitioning Contract

Every dataset adheres to the strict 3-way split:
$$\mathcal{D} = \mathcal{D}_{\text{train}} \cup \mathcal{D}_{\text{val}} \cup \mathcal{D}_{\text{test}}$$

- **Train Split (70%):** Gradient updates only.
- **Validation Split (15%):** Monitored every epoch for loss divergence, hyperparameter selection, and early stopping.
- **Test Split (15%):** Locked out until the user explicitly requests final model evaluation.
- **Stratification:** Mandatory for all classification tasks to preserve class proportions across partitions.
