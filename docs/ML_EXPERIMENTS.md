# Empirical Benchmarks & Scientific Methodology — NeuroBenchmark Lab

## 1. Academic Benchmark Suites

NeuroBenchmark Lab structures its experiments into **two flagship academic benchmark suites**, derived directly from the foundational lab curriculum:

---

### Benchmark Suite 1: The Overfitting & Regularization Suite
*(Derived from `model_training_evaluation.ipynb`)*

**Scientific Hypothesis:**  
When dataset size is constrained and noise is high, an overparameterized MLP will memorize training noise (high training accuracy, diverging validation loss). Applying explicit regularization (Dropout, L2 Weight Decay) or implicit optimization regularization (Early Stopping) will constrain effective capacity and improve generalization.

#### Experimental Protocol:
1. **Dataset:** Small Noisy Clusters ($N=60$, 30 samples/class, feature noise $\sigma=1.8$).
2. **Model Baseline:** 3-layer MLP (`[128, 64, 32]`), ReLU, No Regularization.
3. **Four Comparative Arms:**
   - **Arm A (Baseline Overfit):** Trained for 100 epochs, no dropout, weight decay = 0.
   - **Arm B (Dropout Regularization):** Same architecture with `Dropout(p=0.4)` between hidden layers.
   - **Arm C (L2 Weight Decay):** Same architecture with `weight_decay=0.01` in Adam optimizer.
   - **Arm D (Early Stopping):** Same architecture with validation loss monitoring, `patience=10`, and best weights checkpoint restoration.
4. **Standard Output Deliverables:**
   - Unified Comparison Table (Train Loss, Val Loss, Test Accuracy, Generalization Gap: $|\text{Loss}_{\text{val}} - \text{Loss}_{\text{train}}|$).
   - Overlaid Loss Trajectories in Plotly (demonstrating how early stopping halts at the validation inflection point).

---

### Benchmark Suite 2: Modality & Architecture Suite (MLP vs. CNN on Vision)
*(Derived from `torchvision_and_cnn.ipynb`)*

**Scientific Hypothesis:**  
Fully connected layers ignore the 2D spatial locality of image pixels, causing an explosion in parameter count without achieving translation invariance. Convolutional layers with weight sharing and spatial pooling achieve superior test accuracy with a drastically reduced parameter footprint.

#### Experimental Protocol:
1. **Dataset:** MNIST / FashionMNIST ($28 \times 28$ grayscale images).
2. **Model Architectures Compared:**
   - **MLP Architecture:**  
     `Flatten()` $\rightarrow$ `Linear(784, 128)` $\rightarrow$ `ReLU()` $\rightarrow$ `Linear(128, 64)` $\rightarrow$ `ReLU()` $\rightarrow$ `Linear(64, 10)`  
     *Calculated Parameters:* $\approx 109,386$ parameters.
   - **CNN Architecture:**  
     `Conv2d(1, 16, 3)` $\rightarrow$ `ReLU()` $\rightarrow$ `MaxPool2d(2)` $\rightarrow$  
     `Conv2d(16, 32, 3)` $\rightarrow$ `ReLU()` $\rightarrow$ `MaxPool2d(2)` $\rightarrow$  
     `Flatten()` $\rightarrow$ `Linear(32 * 5 * 5, 10)`  
     *Calculated Parameters:* $\approx 12,874$ parameters.
3. **Standard Output Deliverables:**
   - **Parameter Efficiency Ratio:** $\frac{\text{Params}_{\text{MLP}}}{\text{Params}_{\text{CNN}}} \approx 8.5\times$ fewer parameters in CNN.
   - **Convergence Curves:** Accuracy vs. Epoch for both models on identical train/val splits.
   - **Sample Prediction Grid:** Random sample of 16 test images labeled with True vs. Predicted classes, color-coded **Green** (correct classification) and **Red** (misclassification).

---

## 2. Rule-Based Diagnostic Advisor

The platform evaluates experiment metrics post-training to generate automated, transparent diagnostic feedback:

| Observed Empirical Metric | Root-Cause Diagnosis | Actionable Advice Given to Learner |
|---|---|---|
| $\text{Train Loss} \le 0.05 \text{ and } \text{Val Loss} > \text{Train Loss} + 0.35$ | **Severe Overfitting** | The network is memorizing training points. In Benchmark 1, enable Dropout ($p=0.4$) or L2 Weight Decay ($0.01$). |
| $\text{Train Acc} < 0.65 \text{ and } \text{Val Acc} < 0.65$ | **Underfitting / Insufficient Capacity** | The model capacity is too low or learning rate is too small. Increase layer widths or epochs. |
| MLP accuracy stalls on Vision data while CNN converges rapidly | **Spatial Locality Deficiency** | Fully connected layers treat pixels independently. Convolutions preserve local spatial features and reduce parameter count. |
| High Accuracy ($>90\%$) but Minority Recall $< 30\%$ on Breast Cancer | **Class Imbalance Trap** | The model is predicting the majority class. Rely on F1-Score and Confusion Matrix rather than raw accuracy. |
