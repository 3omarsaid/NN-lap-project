# NeuroBenchmark Lab — 1-Page Oral Defense & Code Walkthrough

## 1. From-Scratch PyTorch Architectures & Tensor Shapes

### A. `MLP` ([src/models/mlp.py](src/models/mlp.py))
- **Tabular input** `(B, D)` or **Vision flattened input** `(B, C, H, W) -> Flatten() -> (B, C*H*W)`:
  - For each hidden width `w` in `hidden_layers`:
    `Linear(prev, w)` → `(BatchNorm1d)` → `ReLU / Tanh / LeakyReLU` → `(Dropout(p))`
  - Output head: `Linear(last_w, output_dim)` → shape `(B, output_dim)`.
- **Task-adaptive output & loss** ([src/experiments/service.py](src/experiments/service.py)):
  - Regression (`medical_insurance`): `output_dim = 1`, `nn.MSELoss()`
  - Binary classification (`heart_disease`, `two_moons`): `output_dim = 1`, `nn.BCEWithLogitsLoss()`
  - Multiclass (`blood_cells`, `pneumonia_xray`): `output_dim = num_classes`, `nn.CrossEntropyLoss()`

### B. 3-Block Global-Avg-Pool `CNN` ([src/models/cnn.py](src/models/cnn.py))
Resolution- and channel-agnostic (`in_channels=1` for Grayscale, `in_channels=3` for RGB):
1. **`block1`**: `Conv2d(C, 16, k=3, pad=1)` → `BatchNorm2d(16)` → `ReLU` → `MaxPool2d(2)` ⇒ `(B, 16, H/2, W/2)`
2. **`block2`**: `Conv2d(16, 32, k=3, pad=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2)` ⇒ `(B, 32, H/4, W/4)`
3. **`block3`**: `Conv2d(32, 64, k=3, pad=1)` → `BatchNorm2d(64)` → `ReLU` → `AdaptiveAvgPool2d((1, 1))` ⇒ `(B, 64, 1, 1)`
4. **`classifier`**: `Flatten()` → `Dropout(p)` → `Linear(64, num_classes)` ⇒ `(B, num_classes)`

- **Why `AdaptiveAvgPool2d((1, 1))`?** Replaces fixed flattened spatial dimensions (`32 * 5 * 5`), allowing the exact same CNN class to run on 28×28, 32×32, 64×64, grayscale, or RGB images without rewriting linear layer sizes.
- **Spatial feature extraction:** `CNN.extract_feature_maps(x)` returns `block1` `(1, 16, 14, 14)` and `block2` `(1, 32, 7, 7)` activation maps plotted in the Vision tab.

---

## 2. MLP vs. CNN Trainable Parameter Math (`count_parameters`)
Computed in [src/models/utils.py](src/models/utils.py) via `sum(p.numel() for p in model.parameters() if p.requires_grad)`:

| Model & Modality | Exact Parameter Breakdown | Total Params |
|---|---|---:|
| **RGB Vision MLP** (`3×28×28 = 2,352`, `[128, 64]`, 8 classes) | `(2352×128+128) + (128×64+64) + (64×8+8)` | **309,960** |
| **RGB Vision CNN** (`in_channels=3`, 8 classes) | `(16×3×9+16+32) + (32×16×9+32+64) + (64×32×9+64+128) + (64×8+8)` | **24,328** (**12.74× fewer**) |
| **Grayscale Vision MLP** (`1×28×28 = 784`, `[128, 64]`, 2 classes) | `(784×128+128) + (128×64+64) + (64×2+2)` | **108,866** |
| **Grayscale Vision CNN** (`in_channels=1`, 2 classes) | `(16×1×9+16+32) + (32×16×9+32+64) + (64×32×9+64+128) + (64×2+2)` | **23,650** (**4.60× fewer**) |

---

## 3. Where Core Deep Learning Mechanisms Live in Code

| Mechanism | Exact File & Symbol | How It Works |
|---|---|---|
| **Dropout** | [src/models/mlp.py](src/models/mlp.py) (`nn.Dropout(dropout)`), [src/models/cnn.py](src/models/cnn.py) | Randomly zeroes activations during `model.train()`; automatically disabled during `model.eval()`. |
| **L2 Regularization** | [src/experiments/service.py](src/experiments/service.py) (`torch.optim.Adam(..., weight_decay=weight_decay)`) | Adds $\lambda \|w\|_2^2$ weight penalty directly to optimizer updates. |
| **Early Stopping** | [src/training/trainer.py](src/training/trainer.py) (`Trainer.fit_iter`) | Tracks `val_loss` with `patience`; stops early and restores `best_state` **only** when `early_stopping=True`. |
| **Leakage-Free Tabular Preprocessing** | [src/datasets/preprocessing.py](src/datasets/preprocessing.py) (`TabularPreprocessor`) | Splits 70/15/15 first; fits `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` on **Train only**. |
| **Custom Vision Loader & Train Normalization** | [src/datasets/vision.py](src/datasets/vision.py) (`ImageFolderDataset`, `compute_train_channel_stats`) | Reads local PNGs via `PIL.Image`; computes channel `mean`/`std` on **Train split only**; augments Train only via `torchvision.transforms.v2`. |

---

## 4. Real-World Local Datasets & Sources
Generated compactly (< 10 MB total) via [scripts/prepare_datasets.py](scripts/prepare_datasets.py):
1. **Palmer Penguins (`data/tabular/penguins.csv`)** — *Palmer Station Antarctica LTER*: 344 rows, 6 intuitive features, 3 penguin species (`Adelie`, `Chinstrap`, `Gentoo`).
2. **Auto MPG (`data/tabular/auto_mpg.csv`)** — *UCI Auto MPG*: 398 rows, 7 intuitive car specs, continuous `mpg` regression.
3. **Heart Disease (`data/tabular/heart_disease.csv`)** — *UCI Machine Learning Repository (Cleveland Processed Heart Disease)*: 283 rows (+ 20 held-out rows in `demo_images/sample_heart_upload.csv`), 13 mixed numeric & categorical features with 4 real missing values, binary target.
4. **Medical Insurance Cost (`data/tabular/medical_insurance.csv`)** — *Medical Cost Personal Dataset (Lantz / Machine Learning with R)*: 1,338 rows, 6 mixed features (`age, sex, bmi, children, smoker, region`), continuous regression target `charges`.
5. **Fruits Recognition (`data/vision/fruits/<class>/*.png`)** — *Fruits-360 Dataset*: 600 local 32×32 RGB PNGs across 4 fruit classes (`apple`, `banana`, `orange`, `strawberry`).
6. **Animals Recognition (`data/vision/animals/<class>/*.png`)** — *CIFAR-10 Animal Subset*: 1,500 local 32×32 RGB PNGs across 5 animal classes (`bird`, `cat`, `deer`, `dog`, `horse`).
7. **Blood Cells Microscopy (`data/vision/blood_cells/<class>/*.png`)** — *Acevedo et al. / MedMNIST BloodMNIST*: 2,000 local 28×28 RGB PNGs across 8 peripheral blood cell types.
8. **Pneumonia Chest X-Rays (`data/vision/pneumonia_xray/<class>/*.png`)** — *Kermany et al. / MedMNIST PneumoniaMNIST*: 1,600 local 28×28 Grayscale PNGs (`normal` vs. `pneumonia`).
9. **Two Moons (`two_moons`)** — *scikit-learn `make_moons`*: Optional 2D synthetic manifold for decision-boundary visualization.
