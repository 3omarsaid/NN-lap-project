# Testing Strategy & Quality Assurance — NeuroBenchmark Lab

## 1. Quality Control Architecture

NeuroBenchmark Lab employs automated testing to detect both **traditional software regressions** and **silent machine learning failures** (such as broken gradient flow, tensor shape broadcast errors, and data leakage).

```
        / \
       /   \     Level 4: UI Smoke Tests (Streamlit Imports, Session State Init)
      /-----\
     /       \    Level 3: ML Sanity & Convergence (Overfit Tiny Batch, Loss Drop)
    /---------\
   /           \   Level 2: Modality & Architecture Tests (MLP Shapes, CNN Shapes, Parameter Counts)
  /-------------\
 /               \  Level 1: Core Unit Tests (Data Leakage, Stratification, Metrics, Serialization)
-------------------
```

---

## 2. Test Suite Specifications

| Test Module | Target File | What It Verifies | Failure It Prevents |
|---|---|---|---|
| **Data Leakage Safeguard** | `tests/test_leakage.py` | `Preprocessor.fit()` called strictly on train; transforming validation/test sets leaves $\mu, \sigma$ unchanged. | **Data Leakage:** Overly optimistic validation scores caused by test set statistical contamination. |
| **Splitting & Stratification** | `tests/test_splitting.py` | Partition disjointness ($Train \cap Val \cap Test = \emptyset$) and class ratio consistency. | Class vanishing or distribution drift between training and testing sets. |
| **MLP Architecture** | `tests/test_mlp.py` | Forward pass output tensor dimensions: `(N, 1)` for regression/binary, `(N, C)` for multiclass. | Dimension mismatch errors in loss functions (e.g., target shape `(N,)` vs pred shape `(N, 1)`). |
| **CNN Architecture** | `tests/test_cnn.py` | Forward pass of `(N, 1, 28, 28)` produces logits `(N, 10)`; pooling and conv layers calculate correct spatial reductions. | Broken image dimension flattening before the linear classifier. |
| **Parameter Counting** | `tests/test_param_counter.py` | `count_parameters(model)` matches hand-calculated weights + biases for both MLP and CNN. | Faulty architectural comparisons between model families. |
| **Overfit Tiny Batch** | `tests/test_overfit_tiny_batch.py` | A 10-sample batch achieves $> 98\%$ accuracy or loss $< 0.01$ within 50 epochs. | Broken backpropagation, missing `optimizer.step()`, or frozen gradients. |
| **Eval Mode Invariance** | `tests/test_eval_mode.py` | Model outputs are identical across consecutive runs when `model.eval()` is set (Dropout disabled). | Stochastic predictions occurring during inference. |
| **Early Stopping** | `tests/test_early_stopping.py` | Training terminates after `patience` non-improving validation epochs; best model checkpoint weights are restored. | Overfitted final weights being saved instead of the optimal generalization checkpoint. |
| **Model Round-Trip** | `tests/test_persistence.py` | Saving model weights (`.pt`) + preprocessor and reloading yields identical predictions ($\text{diff} < 10^{-6}$). | Broken checkpoint serialization or state_dict key mismatches. |
| **UI Smoke Tests** | `tests/test_ui_smoke.py` | Streamlit entrypoint and tab modules import cleanly without execution errors. | Breaking UI regressions slipping past CI. |

---

## 3. Mandatory ML Sanity Verification

### 3.1 Overfit Tiny Batch (Sanity Check)
```python
def test_overfit_tiny_batch():
    X_tiny = torch.randn(10, 2)
    y_tiny = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    model = MLP(input_dim=2, hidden_layers=[32], output_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = torch.nn.CrossEntropyLoss()
    
    for _ in range(80):
        optimizer.zero_grad()
        loss = criterion(model(X_tiny), y_tiny)
        loss.backward()
        optimizer.step()
        
    assert loss.item() < 0.05, f"MLP failed to overfit tiny batch! Loss: {loss.item()}"
```

### 3.2 CNN Forward Dimension Check
```python
def test_cnn_output_shape():
    batch_images = torch.randn(4, 1, 28, 28)
    cnn = CNNModel(num_classes=10)
    output = cnn(batch_images)
    assert output.shape == (4, 10), f"Expected shape (4, 10), got {output.shape}"
```
