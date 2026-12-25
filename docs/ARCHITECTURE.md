# Architecture & Deep Learning Pipelines

This document describes the balanced, modular architecture of **NeuroBenchmark Lab** — designed so that **all 7 team members** own both a core Deep Learning module in `src/` and a thin, secondary GUI section in `app/`.

---

## 1. High-Level System Flow

```mermaid
flowchart LR
    subgraph Data["Data Layer (Members 1 & 2)"]
        TCSV["CSV File / Upload"] --> TD["src/tabular_data.py\n(Member 1)"]
        VZIP["Image Folder / .zip"] --> VD["src/vision_data.py\n(Member 2)"]
    end

    subgraph Models["Model Layer (Members 3 & 4)"]
        MLP["src/mlp.py\n(Member 3)"]
        CNN["src/cnn.py\n(Member 4)"]
    end

    subgraph Core["Training, Metrics & Inference (Members 5, 6, 7)"]
        TR["src/trainer.py\n(Member 5)"]
        MT["src/metrics.py\n(Member 6)"]
        INF["src/inference.py\n(Member 7)"]
    end

    UI["Thin GUI: app/main.py, app/components.py, app/views/\n(Shared secondary sections across Members 1-7)"]

    TD --> MLP
    VD --> CNN
    VD --> MLP
    MLP --> TR
    CNN --> TR
    TR --> MT
    TR --> INF
    MT --> UI
    INF --> UI
```

---

## 2. Primary Deep Learning Modules (`src/`)

1. **`src/tabular_data.py` (Member 1 — Tabular Data & Leakage-Free Preprocessing):**
   - Safe CSV reading (`read_tabular_df`) from path or `bytes` (`io.BytesIO`).
   - Data-aware suggestions (`suggest_target_col`, `suggest_task`, `suggest_drop_cols`).
   - 3-way split (`70/15/15` or `80/10/10`, stratified for classification when possible).
   - Leakage-free `ColumnTransformer` fitted **strictly on `X_train`**: median imputation + `StandardScaler` for numeric columns, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical columns.

2. **`src/vision_data.py` (Member 2 — Vision Pipeline & Augmentation):**
   - Safe `.zip` extraction (`extract_vision_zip`) with path-traversal protection (`is_relative_to`) and `__MACOSX` filtering.
   - `resolve_vision_root` unwraps nested folders and Kaggle-style `train/test/val` layouts.
   - `inspect_vision_folder` validates ≥ 2 non-empty class directories and counts images per class before training.
   - Optional training-only augmentation (`Horizontal Flip`, `Flip + Rotation`) plus `Resize` + `ToTensor` + `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.

3. **`src/mlp.py` (Member 3 — MLP & Activations):**
   - Configurable `MLP` supporting tabular `(B, F)` and flattened image `(B, C*H*W)` inputs.
   - Supports `ReLU`, `LeakyReLU`, `Tanh`, and `GELU` activations + optional `Dropout`.
   - Includes `layer_summary(input_shape)` to trace output shapes and parameter counts per layer, plus `count_params(model)`.

4. **`src/cnn.py` (Member 4 — CNN & BatchNorm):**
   - 3-block `CNN`: `block1` & `block2` (`Conv2d 3×3 → BatchNorm2d → ReLU → MaxPool2d(2)`), `block3` (`Conv2d 3×3 → BatchNorm2d → ReLU → AdaptiveAvgPool2d(1,1)`), and `classifier` (`Flatten → Dropout → Linear`).
   - Includes `layer_summary(image_size)` to inspect spatial downsampling and parameter efficiency compared to flattened MLPs.

5. **`src/trainer.py` (Member 5 — Training Loop & Regularization):**
   - Automatic CUDA/CPU selection (`get_device`, `get_device_label`).
   - `train_model` runs `CrossEntropyLoss` (classification) or `MSELoss` (regression) with `Adam(lr=lr, weight_decay=weight_decay)` (L2 regularization).
   - Supports optional Early Stopping (`patience=5`) that restores best `val_loss` weights and reports `best_epoch` accurately so metrics always match the evaluated weights.

6. **`src/metrics.py` (Member 6 — Evaluation Metrics & Fit Diagnostics):**
   - `evaluate_model` computes `train_loss`, `val_loss`, and `test_loss` plus:
     - **Classification:** `Accuracy`, weighted `Precision`, `Recall`, `F1`, `Confusion Matrix`, and `Per-Class Metrics`.
     - **Regression:** `R²`, `RMSE`, `MAE`, and `MSE`.
   - `diagnose_fit` classifies outcomes into **`Overfitting`**, **`Underfitting`**, or **`Good Generalization`** with actionable suggestions.

7. **`src/inference.py` (Member 7 — Single-Sample Inference & Confidence):**
   - `predict_tabular_sample` and `predict_image` run `model.eval()` + `torch.no_grad()`, returning predicted labels/values, softmax confidence, full probability distribution, and `top_k_probs`.
   - `compare_prediction` checks predicted vs. ground-truth labels (`is_correct`) or computes regression `abs_error`.

---

## 3. Thin Shared GUI Layer (`app/`)

The UI contains **zero ML logic** — it only collects parameters and renders outputs returned by `src/`:

- **`app/views/tabular.py`:** `# === Member 1 ===` (`_render_tabular_data_config`) + `# === Member 3 ===` (`render_tabular_view`).
- **`app/views/vision.py`:** `# === Member 2 ===` (`_render_vision_data_config`) + `# === Member 4 ===` (`render_vision_view`).
- **`app/components.py`:**
  - `# === Member 5 ===` (`render_training_curves`)
  - `# === Member 6 ===` (`render_evaluation_panel`)
  - `# === Member 7 ===` (`render_tabular_tester`, `render_vision_tester`)
- **`app/main.py`:** `# === Member 7 ===` (minimal 2-tab entry point with `sys.path` bootstrap).

---

## 4. Evaluation Metrics & Fit Diagnostics Reference

### Classification
| Metric | Meaning |
| :--- | :--- |
| **Accuracy** | Overall fraction of correct predictions `(TP + TN) / Total` |
| **Precision (weighted)** | Trustworthiness of positive predictions across classes |
| **Recall (weighted)** | Coverage of true instances across classes |
| **F1-Score (weighted)** | Harmonic mean of Precision & Recall |
| **Confusion Matrix** | `Actual × Predicted` class count matrix |
| **Per-Class Report** | Precision, Recall, F1, and Support per individual class |

### Regression
| Metric | Meaning |
| :--- | :--- |
| **R²** | Variance explained by the model (`1.0` = perfect) |
| **RMSE** | Root mean squared error in target units |
| **MAE** | Mean absolute error in target units |
| **MSE** | Mean squared error (matches training loss) |

### Fit Diagnostics
- **Overfitting:** `train_acc - val_acc >= 0.10` or `val_loss > train_loss * 1.35` → try Dropout, L2 Weight Decay, Augmentation, or Early Stopping.
- **Underfitting:** low train/val accuracy (`< 0.65 / < 0.60`) or low `R² < 0.20` → try more epochs, wider hidden layers, or tuning LR.
- **Good Generalization:** train and validation metrics are closely aligned.

---

## 5. 7-Member Presentation Guide

| Member | Primary DL (`src/`) | Secondary GUI (`app/`) | What to Explain |
| :--- | :--- | :--- | :--- |
| **1** | `tabular_data.py` | Tabular data picker | Leakage-free preprocessing, NaNs/categories, target & ID detection |
| **2** | `vision_data.py` | Vision picker & aug | `ImageFolder`, zip safety, Kaggle `train/` layout, train-only augmentation |
| **3** | `mlp.py` | MLP controls & table | Dense layers, `ReLU`/`LeakyReLU`/`Tanh`/`GELU`, shape tracing, param count |
| **4** | `cnn.py` | CNN/MLP controls & table | Conv + BatchNorm + MaxPool + GAP, why CNNs beat flattened MLPs in param efficiency |
| **5** | `trainer.py` | Training curves | Forward/backward pass, Adam, L2 weight decay, Early Stopping |
| **6** | `metrics.py` | Metrics & diagnostics | Classification/regression metrics, Confusion Matrix, Overfitting vs. Underfitting |
| **7** | `inference.py` | Testers & `app/main.py` | `eval()` inference, softmax confidence, top-K probabilities, ground-truth comparison |
