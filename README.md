# NeuroBenchmark Lab — Deep Learning PoC

A lean, balanced **7-member PyTorch Proof of Concept** built with Streamlit. Every team member owns **one Primary Deep Learning module (`src/`)** and **one Secondary minimal GUI section (`app/`)**, covering core Deep Learning topics in a single **Train & Evaluate** step:

- **Tabular Pipeline (MLP & Regularization):** CSV upload/selection, data-aware config (`Target`, `Task`, `Drop Columns`, `Split`, `Batch Size`), leakage-free preprocessing, configurable `MLP` (`ReLU`, `LeakyReLU`, `Tanh`, `GELU`), Dropout, L2 Weight Decay, Early Stopping, fit diagnostics, full metrics, and single-row test inference.
- **Vision Pipeline (CNN vs. MLP):** Built-in folders or uploaded `.zip` archives (including Kaggle-style `train/` layouts), class inspection, Data Augmentation (`None`, `Horizontal Flip`, `Flip + Rotation`), `CNN` vs. flattened `MLP`, layer shape summary, full metrics, and single-image test/upload inference.

---

## 1. Fair 7-Member Ownership (Primary DL + Secondary GUI)

| Member | Primary Deep Learning Module (`src/`) | Secondary Thin GUI Section (`app/`) |
| :--- | :--- | :--- |
| **Member 1** | `src/tabular_data.py` — Tabular ingestion & leakage-free preprocessing | `app/views/tabular.py` (`# === Member 1 ===`: CSV picker & data config) |
| **Member 2** | `src/vision_data.py` — Vision zip/folder loading & augmentation | `app/views/vision.py` (`# === Member 2 ===`: folder/zip picker & data config) |
| **Member 3** | `src/mlp.py` — `MLP`, activations (`ReLU`/`LeakyReLU`/`Tanh`/`GELU`) & shape tracer | `app/views/tabular.py` (`# === Member 3 ===`: MLP controls, layer summary & run) |
| **Member 4** | `src/cnn.py` — 3-block `CNN`, BatchNorm, GAP & block shape tracer | `app/views/vision.py` (`# === Member 4 ===`: CNN/MLP controls, layer summary & run) |
| **Member 5** | `src/trainer.py` — PyTorch training loop, Adam, L2 & Early Stopping | `app/components.py` (`# === Member 5 ===`: `render_training_curves`) |
| **Member 6** | `src/metrics.py` — Classification/Regression metrics & fit diagnostics | `app/components.py` (`# === Member 6 ===`: `render_evaluation_panel`) |
| **Member 7** | `src/inference.py` — Single-sample inference, softmax & top-K confidence | `app/components.py` (`# === Member 7 ===`: sample testers) + `app/main.py` |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline diagram, metric reference, and presentation guide.

---

## 2. Project Structure

```text
NN lap project/
├── app/
│   ├── main.py                  # Member 7: App shell & 2-tab layout
│   ├── components.py            # Members 5, 6, 7: Shared thin UI widgets
│   └── views/
│       ├── tabular.py           # Members 1 & 3: Tabular config & MLP runner
│       └── vision.py            # Members 2 & 4: Vision config & CNN/MLP runner
├── src/
│   ├── tabular_data.py          # Member 1: Tabular data & preprocessing
│   ├── vision_data.py           # Member 2: Vision pipeline & augmentation
│   ├── mlp.py                   # Member 3: MLP & layer summary
│   ├── cnn.py                   # Member 4: CNN & block summary
│   ├── trainer.py               # Member 5: Training loop & regularization
│   ├── metrics.py               # Member 6: Metrics & fit diagnostics
│   └── inference.py             # Member 7: Inference & confidence helper
├── data/
│   ├── tabular/                 # Built-in CSV datasets (auto_mpg, heart_disease, penguins, ...)
│   └── vision/                  # Built-in image datasets (animals, blood_cells, fruits, ...)
├── demo_images/
│   ├── sample_custom_upload.csv # Ready-to-upload CSV (non-last target + ID column)
│   └── sample_fruits_upload.zip # Ready-to-upload 4-class vision zip (100 images)
└── docs/
    └── ARCHITECTURE.md          # Pipelines, architecture, metrics & 7-member guide
```

---

## 3. Quickstart

```powershell
cd "NN lap project"
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/main.py
```

---

## 4. How to Test Any New Dataset

- **Sample CSV (`Tabular` tab):** Upload `demo_images/sample_custom_upload.csv`. It suggests `passed` as target (non-last column) and `student_id` to drop. Click **Train & Evaluate**, inspect metrics & layer summary, then test unseen rows with the slider.
- **Sample `.zip` (`Vision` tab):** Upload `demo_images/sample_fruits_upload.zip` (100 images, 4 classes). Compare `CNN` vs `MLP (Flattened)` and test any unseen image with the slider or by uploading a single image from `demo_images/`.
- **External / Kaggle datasets:** Upload any `.csv` directly, or zip images as `<class_name>/*.png|jpg` (Kaggle `train/<class_name>/*.png|jpg` is auto-detected) and upload in the **Vision** tab.
