# Architectural Decision Records (ADRs) — NeuroBenchmark Lab

## ADR-001: Machine Learning Framework Selection (PyTorch CPU)
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** The project requires an educational deep learning framework that exposes the underlying mechanics of optimization and neural architectures.
- **Decision:** Standardize on **PyTorch (CPU-only)**.
- **Consequences:** Exposes canonical training steps (`zero_grad`, forward, loss, backward, `step`); aligns with modern deep learning research.

---

## ADR-002: Presentation Layer Selection (Streamlit)
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** Rapid, pythonic, multi-tab interactive dashboard capable of live chart streaming and side-by-side benchmarking.
- **Decision:** Use **Streamlit**.
- **Consequences:** Simple state isolation via `st.session_state`; direct integration with Plotly charts; native free deployment to Streamlit Community Cloud.

---

## ADR-003: Monolithic Single-Process Architecture (Direct Python Calls)
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** Deciding whether to place a REST API (FastAPI) between the UI and the ML core engine.
- **Decision:** **Do NOT use FastAPI.** Build a single-process Python application where presentation directly imports application and ML core services.
- **Consequences:** Zero network latency, zero serialization overhead, single unified debugging stack, and zero hosting costs.

---

## ADR-004: File-Based JSON Experiment Store vs. Database Overhead
- **Status:** Accepted
- **Date:** 2026-11-21
- **Context:** Need an experiment tracking and model storage mechanism that is 100% transparent and inspectable for an academic course project.
- **Decision:** Use a **Directory-based JSON Experiment Store** (`config.json`, `history.json`, `metrics.json`, `model.pt`) with ZIP export/import functionality.
- **Consequences:** Zero external database engines (no SQLite or Postgres overhead); files can be directly opened in any text editor; portable across cloud restarts.

---

## ADR-005: Structural Data Leakage Prevention via Isolated Preprocessor
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** Preventing data leakage during feature scaling and splitting.
- **Decision:** Enforce data leakage prevention **by design** using an encapsulated `Preprocessor` class where `fit()` is restricted to training data.
- **Consequences:** Eliminates silent contamination of validation and test distributions.

---

## ADR-006: Ephemeral Cloud Storage Mitigation ("Seed & Export" Pattern)
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** Free cloud hosting resets disk changes upon container restarts.
- **Decision:** Ship curated demo benchmark runs in Git (`artifacts/demo_experiments/`), store visitor runs in session state, and provide **Export / Import Bundle (.zip)** functionality.
- **Consequences:** Self-contained, zero cloud database subscription costs.

---

## ADR-007: Package & Environment Management with uv
- **Status:** Accepted
- **Date:** 2026-11-12
- **Context:** Python package management on Windows.
- **Decision:** Standardize on **`uv`** for dependency resolution and virtual environments.
- **Consequences:** Sub-second virtual environment creation and package installation on Windows.

---

## ADR-008: Dual-Modality Architecture (Tabular MLPs & Vision CNNs)
- **Status:** Accepted
- **Date:** 2026-11-21
- **Context:** Examination of course lab source notebooks (`model_training_evaluation.ipynb` and `torchvision_and_cnn.ipynb`) revealed that the curriculum covers both tabular/overfitting dynamics and vision/CNN architectures.
- **Decision:** Expand the platform from tabular-only to a **Dual-Modality Benchmarking Platform**:
  1. *Tabular/Synthetic Lab:* 1D Regression, 2D Classification, and the 4-way Overfitting Benchmark (Baseline vs. Dropout vs. L2 vs. Early Stopping).
  2. *Vision Lab:* MNIST/FashionMNIST, Data Augmentation (`transforms.v2`), and the explicit architectural benchmark of **MLP vs. CNN** with parameter counting and sample prediction grid visualizer.
- **Consequences:**
  - Fully aligns the project with the entire academic curriculum.
  - Answers the core research question: how data geometry dictates the optimal neural network architecture.
