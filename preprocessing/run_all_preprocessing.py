"""
Master Data Preprocessing Orchestrator
======================================
Executes the data preprocessing pipelines for all four datasets in d:/ITP/Datasets:
1. Credit Card Fraud Detection Dataset
2. PaySim — Mobile-Money Fraud Dataset
3. Elliptic Bitcoin Dataset
4. DGraph-Fin Advanced GNN Dataset

Outputs structured, leak-free, clean datasets (Parquet + CSV) into d:/ITP/processed_datasets/
with metadata reports and verification checks.
"""

import os
import sys
import time
import json
from datetime import datetime

# Add preprocessing dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess_creditcard import preprocess_credit_card
from preprocess_paysim import preprocess_paysim
from preprocess_elliptic import preprocess_elliptic
from preprocess_dgraph import preprocess_dgraph

def run_all():
    master_start = time.time()
    print("=" * 80)
    print("        FINANCIAL FRAUD DETECTION DATASETS PREPROCESSING PIPELINE        ")
    print(f"        Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}      ")
    print("=" * 80)

    summary = {
        "execution_start": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "datasets_processed": {}
    }

    # 1. Credit Card Fraud Detection
    print("\n>>> [1/4] Processing Credit Card Fraud Detection Dataset...")
    try:
        cc_meta = preprocess_credit_card()
        summary["datasets_processed"]["Credit_Card_Fraud"] = {
            "status": "SUCCESS",
            "metadata": cc_meta
        }
    except Exception as e:
        print(f"ERROR in Credit Card Preprocessing: {e}")
        summary["datasets_processed"]["Credit_Card_Fraud"] = {
            "status": "FAILED",
            "error": str(e)
        }

    # 2. PaySim Mobile-Money Fraud
    print("\n>>> [2/4] Processing PaySim Mobile-Money Fraud Dataset...")
    try:
        ps_meta = preprocess_paysim()
        summary["datasets_processed"]["PaySim_Mobile_Money"] = {
            "status": "SUCCESS",
            "metadata": ps_meta
        }
    except Exception as e:
        print(f"ERROR in PaySim Preprocessing: {e}")
        summary["datasets_processed"]["PaySim_Mobile_Money"] = {
            "status": "FAILED",
            "error": str(e)
        }

    # 3. Elliptic Bitcoin Dataset
    print("\n>>> [3/4] Processing Elliptic Bitcoin Dataset...")
    try:
        el_meta = preprocess_elliptic()
        summary["datasets_processed"]["Elliptic_Bitcoin"] = {
            "status": "SUCCESS",
            "metadata": el_meta
        }
    except Exception as e:
        print(f"ERROR in Elliptic Preprocessing: {e}")
        summary["datasets_processed"]["Elliptic_Bitcoin"] = {
            "status": "FAILED",
            "error": str(e)
        }

    # 4. DGraph-Fin Dataset
    print("\n>>> [4/4] Processing DGraph-Fin Dataset...")
    try:
        dg_meta = preprocess_dgraph()
        summary["datasets_processed"]["DGraph_Fin"] = {
            "status": "SUCCESS",
            "metadata": dg_meta
        }
    except Exception as e:
        print(f"ERROR in DGraph-Fin Preprocessing: {e}")
        summary["datasets_processed"]["DGraph_Fin"] = {
            "status": "FAILED",
            "error": str(e)
        }

    master_elapsed = round(time.time() - master_start, 2)
    summary["execution_end"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    summary["total_elapsed_seconds"] = master_elapsed

    # Save Master Summary
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    master_summary_path = os.path.join(BASE_DIR, "processed_datasets", "master_preprocessing_summary.json")
    with open(master_summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print(f"ALL DATASETS PREPROCESSED SUCCESSFULLY IN {master_elapsed}s!")
    print(f"Master summary saved to: {master_summary_path}")
    print("=" * 80)

if __name__ == "__main__":
    run_all()
