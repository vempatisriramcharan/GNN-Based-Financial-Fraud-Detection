# GraphShield: GNN Financial Fraud Intelligence & Forensics Workbench

GraphShield is an advanced, interactive digital asset fraud intelligence and forensic investigation workbench powered by Graph Neural Networks (GraphSAGE, GCN, GAT) and asynchronous Python backend services (`aiohttp.web`).

It is designed to evaluate, benchmark, and investigate illicit financial flows across the **Elliptic Bitcoin Network**, **Credit Card Fraud**, **PaySim Mobile Money**, and **DGraph-Fin**.

---

## 🚀 Instant Quickstart (One-Command Full-Stack Launch)

The asynchronous backend server hosts both the complete interactive SPA interface and the high-throughput REST API:

```powershell
# From the project root:
.\.venv\Scripts\python.exe graphshield/backend/server.py 8000
```

Then open your browser to:
👉 **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

*Tip: You can also open `graphshield/index.html` directly in any browser (Chrome, Edge, Firefox, Safari) for standalone offline mode.*

---

## ⚡ Architecture & Advanced Frameworks

### 1. Asynchronous Backend (`aiohttp.web` 3.14 on Python AsyncIO)
- **Non-blocking Event Loop:** High-concurrency transaction scoring, batch graph inference, and live alert triage.
- **Connection Resilience:** Low-level asyncio socket handling prevents Windows `WinError 10053` (`ConnectionAbortedError`) and broken pipes.
- **CORS Middleware:** Seamless cross-origin support for external frontends and dashboards.
- **Dynamic Checkpoint Switcher:** Live switching across trained model weights in `outputs/checkpoints/` (`graphsage_proposed.pt`, `graphsage_focal.pt`, `graphsage_bce.pt`, `gcn_baseline.pt`, `gat_baseline.pt`).

### 2. Interactive Frontend Interface (High-Performance SPA)
- **Topological Graph Explorer:** Canvas & SVG hybrid physics engine with spring forces, node dragging, zoom/pan, cluster halos, and **animated energy flow particles** representing transaction velocity.
- **Dynamic Decision Threshold Tuner:** Real-time slider ($\tau \in [0.10, 0.90]$) dynamically updating a 4-quadrant Confusion Matrix Heatmap (TP, FP, TN, FN) and financial loss ROI in real time.
- **Multi-Model Benchmark Suite:** 8-model comparison table and interactive SVG Precision-Recall (PR-AUC) / ROC-AUC curves.
- **GNN Forensic Explainability:** Integrated gradient feature attribution chart (Risk Escalators vs Mitigators) and 1-click **FinCEN SAR (Suspicious Activity Report)** generator exportable to JSON/Text.
- **Data Ingestion & Dataset Explorer:** Drag-and-drop CSV parser with automatic schema validation and 4 benchmark dataset explorers.

---

## 📡 REST API Endpoints (Port 8000)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Server uptime, PyTorch runtime version, and active checkpoint status |
| `GET` | `/v1/models` | List active model metadata, parameters, and 8-model catalog |
| `POST` | `/v1/models/select` | Dynamically switch active inference model and optimal threshold |
| `GET` | `/v1/metrics/comparison` | Empirical test split metrics across all 8 benchmark models |
| `POST` | `/v1/predict` | Batch graph topological risk inference over transaction edges |
| `POST` | `/v1/explain` | Saliency feature attribution and 2-hop ego-subgraph extraction |
| `GET` | `/v1/alerts` | Live prioritized suspicious account queue |
| `GET` | `/v1/graph/topology` | Real benchmark topology (nodes, directed edges, and flow volumes) |
| `GET` | `/v1/datasets/sample` | Preprocessed sample records and dataset metadata |
| `POST` | `/v1/audit/sar` | Generate formal FinCEN-compliant Suspicious Activity Report |

---

## 🧪 Verification & Unit Testing

GraphShield features a comprehensive test suite covering loss functions, GraphSAGE architectures, evaluation metrics, graph construction, and asynchronous API endpoints:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

*Results: 24 tests passing in ~0.35s.*
