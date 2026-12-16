# Technology Selection & Research Analysis — NeuroBenchmark Lab

*Date Checked / Verified: November 2026*  
*Primary Environment: Windows 11 / PowerShell, Python 3.12, CPU-only*

---

## 1. Candidate Comparison Matrix

Every candidate is evaluated on a 1–5 scale across nine strict criteria:
1. **Learnability:** Ease of conceptual understanding for the student.
2. **Simplicity:** Cleanliness, minimal boilerplate, low maintenance overhead.
3. **Docs Quality:** Comprehensive, official, up-to-date documentation.
4. **Integration:** Synergy with standard Python ML ecosystem tools.
5. **Windows Experience:** Frictionless install and execution on Windows/PowerShell.
6. **Resource Footprint:** Memory, CPU, disk footprint, and cold-start speed.
7. **Free Deployment:** Feasibility on free-tier hosting platforms (ephemeral storage, RAM limits).
8. **Testability:** Ease of unit, integration, and property testing via `pytest`.
9. **Necessity:** Does it solve a real problem without adding unnecessary complexity?

| Category | Candidates | Learn | Simple | Docs | Integr | Win | Res | Free Dep | Test | Nec | Total (/45) | Decision |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ML Engine** | **PyTorch + Torchvision (CPU)** | 5 | 4 | 5 | 5 | 5 | 4 | 4 | 5 | 5 | **42** | **Selected** |
| | TensorFlow / Keras | 3 | 4 | 4 | 4 | 3 | 3 | 3 | 4 | 3 | **31** | Rejected |
| **Classical ML** | **scikit-learn** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| **Data Structures** | **NumPy + minimal Pandas** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| **Visualization** | **Plotly + Matplotlib** | 4 | 4 | 5 | 5 | 5 | 4 | 5 | 4 | 5 | **41** | **Selected** |
| **UI Framework** | **Streamlit** | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 4 | 5 | **42** | **Selected** |
| | Gradio | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | **37** | Alternative |
| **Backend API** | Direct Python Call | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected (No API)** |
| | FastAPI | 3 | 3 | 5 | 4 | 4 | 3 | 3 | 4 | 1 | **30** | Rejected |
| **Experiment Tracking** | **Custom JSON File Store** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| | MLflow / SQLite Abstraction | 3 | 2 | 4 | 4 | 3 | 2 | 2 | 3 | 2 | **25** | Rejected |
| **Packaging & Env** | **uv** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| **Testing** | **pytest** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| **CI/CD** | **GitHub Actions** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **45** | **Selected** |
| **Hosting** | **Streamlit Community Cloud** | 5 | 5 | 5 | 5 | - | 4 | 5 | 4 | 5 | **38** | **Primary** |

---

## 2. Updated Selection Rationale

### 2.1 PyTorch + Torchvision (CPU)
- **Why Torchvision:** As demonstrated in course lab `torchvision_and_cnn.ipynb`, `torchvision` provides standard vision datasets (MNIST, FashionMNIST) and the modern `torchvision.transforms.v2` API for normalization and data augmentation.
- **CPU Footprint Management:** Both `torch` and `torchvision` are installed using the official CPU wheel index:
  `--extra-index-url https://download.pytorch.org/whl/cpu`
  This keeps the total download footprint under 200MB, well within Streamlit Cloud's 1GB memory ceiling.

### 2.2 Streamlined File-Based Experiment Store
- Rather than maintaining multi-backend abstractions (SQLite, In-Memory, JSON), the application uses a **clean, unified directory-based JSON store**:
  - Each experiment folder contains: `config.json`, `history.json`, `metrics.json`, and `model.pt`.
  - Human-readable, 100% reproducible, zero external database overhead, and trivial to bundle into a `.zip` file for export/import.

---

## 3. Official Documentation Links Verified

- **PyTorch Basics & Training:** [PyTorch Tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html)
- **Torchvision Datasets & Transforms v2:** [Torchvision v2 Transforms](https://pytorch.org/vision/stable/transforms.html)
- **scikit-learn Preprocessing:** [scikit-learn Scalers & Splitting](https://scikit-learn.org/stable/modules/preprocessing.html)
- **Streamlit Session State:** [Streamlit State Management](https://docs.streamlit.io/develop/concepts/architecture/session-state)
- **Plotly Python:** [Plotly Open Source Graphing](https://plotly.com/python/)
