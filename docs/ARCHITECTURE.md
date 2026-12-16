# System Architecture & Component Design — NeuroBenchmark Lab

## 1. Architectural Philosophy & Layer Separation

NeuroBenchmark Lab follows **Clean Architecture principles**, separating presentation, orchestration, and core machine learning algorithms.

The core ML engine is completely agnostic of the user interface: the generic `Trainer` trains both **MLPs on tabular manifolds** and **CNNs on vision data** without knowing whether it is being run from a Streamlit dashboard, a command-line script, or an automated test suite.

```mermaid
graph TD
    subgraph Presentation_Layer ["Presentation Layer (app/)"]
        Dashboard["Streamlit Multi-Tab App (app/main.py)"]
        TabularView["TabularLabView (1D/2D & Overfitting)"]
        VisionView["VisionLabView (MLP vs. CNN & Image Grid)"]
        CompareView["ComparisonView (Side-by-Side & Overlay Curves)"]
    end

    subgraph Application_Layer ["Application Layer (src/experiments/)"]
        BenchService["BenchmarkService"]
        ExpStore["JSONExperimentStore"]
    end

    subgraph ML_Core_Layer ["ML Core Layer (src/)"]
        Trainer["Generic Headless Trainer (src/training/trainer.py)"]
        MLP["MLP Architecture Builder (src/models/mlp.py)"]
        CNN["CNN Architecture Builder (src/models/cnn.py)"]
        ParamCounter["Parameter Counter: count_parameters()"]
        Evaluator["Metrics & Diagnostics (src/evaluation/metrics.py)"]
    end

    subgraph Data_Processing_Layer ["Data Processing Layer (src/datasets/)"]
        TabularGen["Tabular & Synthetic Generator (Moons, Sine, Overfit 30)"]
        VisionLoader["Vision Data Ingestion (MNIST, FashionMNIST)"]
        Preproc["Preprocessor (Fit on Train Only)"]
        Augment["Vision Transforms (transforms.v2)"]
    end

    Dashboard --> TabularView
    Dashboard --> VisionView
    Dashboard --> CompareView
    TabularView --> BenchService
    VisionView --> BenchService
    CompareView --> ExpStore
    BenchService --> TabularGen
    BenchService --> VisionLoader
    BenchService --> Preproc
    BenchService --> Augment
    BenchService --> MLP
    BenchService --> CNN
    BenchService --> ParamCounter
    BenchService --> Trainer
    Trainer --> Evaluator
    BenchService --> ExpStore
```

---

## 2. Core Model Architectures

### 2.1 Multilayer Perceptron (MLP)
- **Use Case:** Tabular datasets, 1D Regression (Sine wave), 2D Classification (Moons, Gaussian clusters).
- **Configurability:** Input dimension, hidden layers list (e.g. `[64, 32]`), activation (`ReLU`, `Tanh`, `LeakyReLU`), output dimension, optional `Dropout` and `BatchNorm1d`.

### 2.2 Convolutional Neural Network (CNN)
- **Use Case:** Computer vision tasks (MNIST / FashionMNIST).
- **Standard Pipeline:**
  $$\text{Input: } (B, 1, 28, 28) \rightarrow \text{Conv2d}(1, 16, 3) \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2)$$
  $$\rightarrow \text{Conv2d}(16, 32, 3) \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2) \rightarrow \text{Flatten} \rightarrow \text{Linear} \rightarrow \text{Output Logits (10)}$$
- **Parameter Inspection:** Incorporates `count_parameters(model)` to explicitly contrast CNN spatial compactness against MLP flattened matrix bloat:
  $$\text{CNN Parameters} \ll \text{MLP Parameters}$$

---

## 3. Data Flow & Leakage-Free Pipeline

```mermaid
sequenceDiagram
    autonumber
    actor User as Learner / Researcher
    participant UI as Streamlit UI
    participant Service as BenchmarkService
    participant Data as Data & Preprocessor
    participant Model as Model (MLP or CNN)
    participant Trainer as Generic Trainer
    participant Store as JSONExperimentStore

    User->>UI: Select Dataset & Architecture (e.g. MLP vs CNN on MNIST)
    UI->>Service: run_benchmark(config)
    Service->>Data: Prepare Splits & Fit Preprocessor on Train Only
    Data-->>Service: TrainLoader, ValLoader, TestLoader
    Service->>Model: Build Model & Count Parameters
    Service->>Trainer: fit(model, train_loader, val_loader)
    
    loop Per Epoch
        Trainer->>Trainer: Train Step (zero_grad -> forward -> loss -> backward -> step)
        Trainer->>Trainer: Validation Step (eval mode, no grad)
        Trainer-->>UI: Yield EpochMetrics (Train Loss, Val Loss, Accuracy)
        UI->>UI: Update Live Plotly Curves
    end

    Trainer-->>Service: TrainingResult (Best Weights Checkpoint)
    Service->>Store: Save Experiment (config.json, history.json, model.pt)
    Service-->>UI: Complete Evaluation Report & Visual Predictions
    UI->>User: Display Metrics, Overlaid Curves, and Green/Red Sample Grid
```

---

## 4. Experiment Storage Schema & Directory Layout

To maintain 100% human inspectability and portability, each experiment is stored in a clean directory:

```
artifacts/
├── demo_experiments/                 # Committed to Git for instant public demo
│   ├── exp_moons_overfit_baseline/
│   │   ├── config.json               # Full hyperparameters and architecture config
│   │   ├── history.json              # Per-epoch loss, val loss, metrics history
│   │   ├── metrics.json              # Final train, validation, and test scores
│   │   └── model.pt                  # PyTorch model state_dict
│   ├── exp_moons_with_dropout/
│   ├── exp_mnist_mlp/
│   └── exp_mnist_cnn/
└── user_experiments/                 # Local user runs (git-ignored)
    └── exp_<timestamp>_<uuid>/
```
