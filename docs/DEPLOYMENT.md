# Deployment Guide & Free-Tier Operational Manual — Neural Network Lab

## 1. Local Development Environment (Windows 11 / PowerShell)

Neural Network Lab is designed to run natively and swiftly on Windows without requiring WSL or Docker for local development.

### Prerequisites:
- Python 3.12 (managed via `uv` or system installation)
- Git (for version control)
- PowerShell (Windows default terminal)

### Setup Instructions:
```powershell
# 1. Clone repository and navigate to root
cd "d:\study\3\1\deep learning\NN lap project"

# 2. Create isolated virtual environment using uv with Python 3.12
uv venv .venv --python 3.12

# 3. Activate the environment in PowerShell
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies (CPU-only PyTorch wheel ensures minimal footprint)
uv pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu

# 5. Run test suite to verify installation
pytest -v

# 6. Launch the Streamlit dashboard locally
streamlit run app/main.py
```

---

## 2. Cloud Deployment Architecture (Zero-Cost Hosting)

To satisfy the zero-cost public hosting requirement, the project is configured for **Streamlit Community Cloud** (primary) and **Hugging Face Spaces** (alternative / backup).

### 2.1 Primary Target: Streamlit Community Cloud
- **Cost:** Free (\$0.00 / month forever).
- **Host Specs:** 1 Shared vCPU, 1.0 GB RAM limit (burst up to ~1.5GB), ephemeral filesystem.
- **Sleep Policy:** Puts app to sleep after 7 days of zero web traffic. First visitor automatically triggers container wake-up within ~30–40 seconds.
- **GitHub Integration:** Auto-deploys on every `git push main`.

#### Deployment Steps:
1. Push repository to a public GitHub repository: `https://github.com/<username>/neural-network-lab`.
2. Visit [share.streamlit.io](https://share.streamlit.io) and authenticate via GitHub.
3. Click **"New app"**.
4. Select the repository, branch (`main`), and set the main file path to `app/main.py`.
5. Under **Advanced settings**, specify Python version: `3.12`.
6. Click **Deploy!**

### 2.2 Critical Build Configuration for Cloud Hosting: `requirements.txt`
To prevent Streamlit Cloud from pulling the 2.5GB CUDA PyTorch wheel (which causes out-of-memory build failures and timeout aborts), the deployment `requirements.txt` must explicitly specify the CPU index:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.5.1+cpu
scikit-learn>=1.5.0
numpy>=1.26.0
pandas>=2.2.0
plotly>=5.24.0
pydantic>=2.8.0
joblib>=1.4.0
```

---

## 3. Ephemeral Storage Strategy: The "Demo & Export" Pattern

Because free cloud containers discard local disk changes upon container restarts, persistent experiment storage is handled through an architectural pattern:

```mermaid
graph TD
    subgraph Deployed_App ["Deployed App on Free Cloud"]
        Seeds["Curated Demo Seeds (Read-Only Git Artifacts)"]
        Session["In-Memory / Session State Store (User Training Runs)"]
        Export["Export Bundle (.zip/.json)"]
        Import["Import Bundle (.zip/.json)"]
    end

    Seeds --> UI["Dashboard UI"]
    Session --> UI
    UI --> Export
    Export --> UserMachine["User's Local Machine"]
    UserMachine --> Import
    Import --> UI
```

1. **Curated Demo Experiments:** High-quality, reproducible experiments (e.g., Two-Moons baseline vs. Two-Moons with Dropout 0.4) are committed directly to the repository under `artifacts/demo_experiments/`. They load instantaneously for any public visitor.
2. **Session-Scoped Storage:** When a visitor trains a new model, it is stored in `st.session_state`. This prevents concurrency collisions between two simultaneous visitors.
3. **Export / Import:** Any visitor can click **"Download Experiment Bundle"** to export their model weights, preprocessor, and metrics as a single zip archive. They can later upload it back to inspect or compare without needing any cloud database accounts.

---

## 4. Resource Limits & Defensive Safeguards

To prevent the hosted application from crashing due to free-tier CPU and RAM limits, the application enforces the following defensive caps in cloud mode:

| Parameter | Local Development Cap | Cloud Deployed Cap | Reason |
|---|:---:|:---:|---|
| **Max Samples ($N$)** | 10,000 | 2,000 | Keeps memory footprint $< 150$ MB. |
| **Max Epochs** | 500 | 150 | Limits training time to $< 10$ seconds on 1 shared vCPU. |
| **Batch Size Range** | 8 – 512 | 16 – 256 | Prevents tiny batches from causing excessive Python loop overhead. |
| **Max Hidden Neurons** | 512 | 128 | Keeps parameter count small and prevents matrix allocation spikes. |
| **Early Stopping** | Optional | Enabled by default (Patience = 10) | Terminates runs as soon as generalization loss stops improving. |

---

## 5. Troubleshooting Common Production Pitfalls

- **Issue:** *App crashes during deployment with `MemoryError` or `OOMKilled`.*  
  **Cause:** The pip resolver attempted to install CUDA libraries.  
  **Fix:** Ensure `--extra-index-url https://download.pytorch.org/whl/cpu` is present at the top of `requirements.txt`.
- **Issue:** *Plotly charts freeze or take too long to render.*  
  **Cause:** Rendering 100,000 points on a 2D meshgrid for decision boundaries.  
  **Fix:** Cap decision boundary mesh resolution to a $100 \times 100$ grid ($10,000$ points max), which renders in $< 100$ ms.
