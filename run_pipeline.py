"""
Root Launcher for the 6-Stage Fraud Detection Pipeline
======================================================
Executes:
1. Financial Transaction Datasets (Credit Card • PaySim • Elliptic • DGraph-Fin)
2. Data Preprocessing and Feature Extraction (Cleaning • Scaling • PCA)
3. Graph Construction (Nodes • Edges • Transaction Relationships)
4. GNN-Based Fraud Detection (GCN • GAT • GraphSAGE and selected enhancements)
5. Final Fraud Prediction (Fraud / Legitimate + Risk Score)
6. Web Dashboard and Visualization (Alerts • Graph Visualization • Analytics • Reports)
"""

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline.master_pipeline import main

if __name__ == "__main__":
    main()
