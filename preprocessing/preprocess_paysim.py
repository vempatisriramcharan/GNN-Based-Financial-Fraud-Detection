"""
PaySim Mobile-Money Fraud Dataset Preprocessing Pipeline
========================================================
Source: d:/ITP/Datasets/PaySim — Mobile-money fraud Dataset/PS_20174392719_1491204439457_log.csv

Features:
- step: maps a unit of time in the real world (1 step is 1 hour). Total 744 steps (30 days).
- type: CASH-IN, CASH-OUT, DEBIT, PAYMENT, and TRANSFER.
- amount: amount of the transaction in local currency.
- nameOrig: customer who started the transaction.
- oldbalanceOrg: initial balance before the transaction.
- newbalanceOrig: customer's new balance after the transaction.
- nameDest: recipient customer ID (or Merchant if starts with 'M').
- oldbalanceDest: recipient initial balance before the transaction.
- newbalanceDest: recipient new balance after the transaction.
- isFraud: actual fraud occurrence (ground truth).
- isFlaggedFraud: business rule benchmark flag (transactions > 200,000).

Preprocessing Steps:
1. Data cleaning & missing value validation.
2. Domain-specific Fraud Feature Engineering:
   - Balance error origin: (oldbalanceOrg - amount) - newbalanceOrig
   - Balance error destination: (oldbalanceDest + amount) - newbalanceDest
   - Zero balance flags: origin and destination zero indicators
   - Amount-to-balance ratio: amount / (oldbalanceOrg + 1)
   - Merchant recipient flag: nameDest starts with 'M'
   - Temporal cyclical features: hour_of_day, day_of_week, hour_sin, hour_cos
3. Categorical Encoding:
   - One-hot encoding of transaction type (type_CASH_IN, type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER)
4. Memory optimization with downcasted numerical dtypes (float32, int8).
5. Train/Validation/Test Split:
   - Stratified split (70% train, 15% val, 15% test) preserving the exact fraud ratio (0.129%).
6. Leakage-Free Scaling:
   - RobustScaler fit ONLY on the training split, applied to train, val, and test.
7. Subsets & Exports:
   - Full dataset (train, val, test splits in Parquet and sample CSVs).
   - High-risk subset (TRANSFER & CASH_OUT only, where 100% of frauds occur).
   - Detailed JSON metadata report.
"""

import os
import gc
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def preprocess_paysim(
    input_path: str = None,
    output_dir: str = None,
    random_state: int = 42
):
    if input_path is None:
        input_path = os.path.join(BASE_DIR, "Datasets", "PaySim — Mobile-money fraud Dataset", "PS_20174392719_1491204439457_log.csv")
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "processed_datasets", "PaySim_Mobile_Money")
    print("=" * 70)
    print("STARTING PAYSIM MOBILE-MONEY FRAUD PREPROCESSING PIPELINE")
    print("=" * 70)
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data with optimized dtypes
    print(f"[1/6] Loading PaySim dataset from: {input_path}")
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float64",
        "nameOrig": "string",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "nameDest": "string",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
        "isFlaggedFraud": "int8"
    }
    df = pd.read_csv(input_path, dtype=dtypes)
    initial_rows, initial_cols = df.shape
    print(f"      Initial shape: {initial_rows:,} rows, {initial_cols} columns")

    # 2. Data Integrity Checks
    print("[2/6] Validating missing values and distributions...")
    missing_dict = df.isnull().sum().to_dict()
    print(f"      Missing values check: {sum(missing_dict.values())} total nulls")
    fraud_count_total = int(df["isFraud"].sum())
    print(f"      Total fraud occurrences: {fraud_count_total:,} ({df['isFraud'].mean():.4%})")

    # 3. Domain-Specific Feature Engineering
    print("[3/6] Engineering domain & behavioral financial features...")
    # Balance discrepancy errors
    df["errorBalanceOrig"] = (df["oldbalanceOrg"] - df["amount"]) - df["newbalanceOrig"]
    df["errorBalanceDest"] = (df["oldbalanceDest"] + df["amount"]) - df["newbalanceDest"]

    # Zero balance flags
    df["is_zero_oldbalanceOrig"] = (df["oldbalanceOrg"] == 0).astype("int8")
    df["is_zero_newbalanceOrig"] = (df["newbalanceOrig"] == 0).astype("int8")
    df["is_zero_oldbalanceDest"] = (df["oldbalanceDest"] == 0).astype("int8")
    df["is_zero_newbalanceDest"] = (df["newbalanceDest"] == 0).astype("int8")

    # Ratio of transaction amount to origin balance
    df["amount_to_oldbalance_ratio"] = np.where(
        df["oldbalanceOrg"] > 0,
        df["amount"] / (df["oldbalanceOrg"] + 1.0),
        0.0
    ).astype("float32")

    # Destination Merchant Indicator
    df["is_dest_merchant"] = df["nameDest"].str.startswith("M").astype("int8")

    # Temporal features
    df["hour_of_day"] = (df["step"] % 24).astype("int8")
    df["day_of_week"] = ((df["step"] // 24) % 7).astype("int8")
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24.0).astype("float32")
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24.0).astype("float32")

    # Log-transformed amount
    df["amount_log"] = np.log1p(df["amount"]).astype("float32")

    # One-hot encode transaction type
    type_dummies = pd.get_dummies(df["type"], prefix="type", dtype="int8")
    df = pd.concat([df, type_dummies], axis=1)

    # Drop high-cardinality IDs and raw categorical
    df = df.drop(columns=["nameOrig", "nameDest", "type"])

    # Downcast floats to float32 for memory efficiency
    float_cols = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                  "errorBalanceOrig", "errorBalanceDest"]
    for col in float_cols:
        df[col] = df[col].astype("float32")

    # 4. Stratified Splitting
    print("[4/6] Performing Stratified Train / Validation / Test Splitting (70/15/15)...")
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    print(f"      Train set: {len(X_train):,} samples (Frauds: {y_train.sum():,}, {y_train.mean():.4%})")
    print(f"      Val set:   {len(X_val):,} samples (Frauds: {y_val.sum():,}, {y_val.mean():.4%})")
    print(f"      Test set:  {len(X_test):,} samples (Frauds: {y_test.sum():,}, {y_test.mean():.4%})")

    # 5. Leakage-Free Scaling on continuous features
    print("[5/6] Fitting RobustScaler on continuous features strictly on Training Split...")
    scale_cols = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                  "errorBalanceOrig", "errorBalanceDest", "amount_to_oldbalance_ratio", "amount_log"]

    scaler = RobustScaler()
    scaled_train = scaler.fit_transform(X_train[scale_cols])
    scaled_val = scaler.transform(X_val[scale_cols])
    scaled_test = scaler.transform(X_test[scale_cols])

    for i, col in enumerate(scale_cols):
        scaled_col_name = f"scaled_{col}"
        X_train[scaled_col_name] = scaled_train[:, i].astype("float32")
        X_val[scaled_col_name] = scaled_val[:, i].astype("float32")
        X_test[scaled_col_name] = scaled_test[:, i].astype("float32")

    # Reattach Target
    train_df = X_train.copy()
    train_df["isFraud"] = y_train

    val_df = X_val.copy()
    val_df["isFraud"] = y_val

    test_df = X_test.copy()
    test_df["isFraud"] = y_test

    # 6. High-Risk Subsets (TRANSFER & CASH_OUT)
    print("      Creating TRANSFER & CASH_OUT specialized fraud subset...")
    tc_train_mask = (train_df["type_TRANSFER"] == 1) | (train_df["type_CASH_OUT"] == 1)
    tc_val_mask = (val_df["type_TRANSFER"] == 1) | (val_df["type_CASH_OUT"] == 1)
    tc_test_mask = (test_df["type_TRANSFER"] == 1) | (test_df["type_CASH_OUT"] == 1)

    tc_train_df = train_df[tc_train_mask].reset_index(drop=True)
    tc_val_df = val_df[tc_val_mask].reset_index(drop=True)
    tc_test_df = test_df[tc_test_mask].reset_index(drop=True)

    # 7. Export Processed Datasets
    print(f"[6/6] Saving processed datasets to: {output_dir}")
    
    # Save Full Parquet files
    train_df.to_parquet(os.path.join(output_dir, "paysim_train.parquet"), index=False)
    val_df.to_parquet(os.path.join(output_dir, "paysim_val.parquet"), index=False)
    test_df.to_parquet(os.path.join(output_dir, "paysim_test.parquet"), index=False)

    # Save High-Risk TRANSFER_CASHOUT Parquet files
    tc_train_df.to_parquet(os.path.join(output_dir, "paysim_transfer_cashout_train.parquet"), index=False)
    tc_val_df.to_parquet(os.path.join(output_dir, "paysim_transfer_cashout_val.parquet"), index=False)
    tc_test_df.to_parquet(os.path.join(output_dir, "paysim_transfer_cashout_test.parquet"), index=False)

    # Save lightweight sample CSVs (100k rows) for easy inspection
    train_df.head(100000).to_csv(os.path.join(output_dir, "paysim_train_sample_100k.csv"), index=False)
    tc_train_df.head(100000).to_csv(os.path.join(output_dir, "paysim_transfer_cashout_train_sample_100k.csv"), index=False)

    # Metadata & Statistics
    metadata = {
        "dataset_name": "PaySim — Mobile-money fraud Dataset",
        "source_file": input_path,
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "initial_rows": int(initial_rows),
        "initial_columns": int(initial_cols),
        "processed_columns": list(train_df.columns),
        "target_column": "isFraud",
        "full_dataset_splits": {
            "train": {
                "rows": int(len(train_df)),
                "fraud_count": int(y_train.sum()),
                "legit_count": int((y_train == 0).sum()),
                "fraud_percentage": float(y_train.mean() * 100)
            },
            "val": {
                "rows": int(len(val_df)),
                "fraud_count": int(y_val.sum()),
                "legit_count": int((y_val == 0).sum()),
                "fraud_percentage": float(y_val.mean() * 100)
            },
            "test": {
                "rows": int(len(test_df)),
                "fraud_count": int(y_test.sum()),
                "legit_count": int((y_test == 0).sum()),
                "fraud_percentage": float(y_test.mean() * 100)
            }
        },
        "transfer_cashout_subset_splits": {
            "train": {
                "rows": int(len(tc_train_df)),
                "fraud_count": int(tc_train_df["isFraud"].sum()),
                "fraud_percentage": float(tc_train_df["isFraud"].mean() * 100)
            },
            "val": {
                "rows": int(len(tc_val_df)),
                "fraud_count": int(tc_val_df["isFraud"].sum()),
                "fraud_percentage": float(tc_val_df["isFraud"].mean() * 100)
            },
            "test": {
                "rows": int(len(tc_test_df)),
                "fraud_count": int(tc_test_df["isFraud"].sum()),
                "fraud_percentage": float(tc_test_df["isFraud"].mean() * 100)
            }
        },
        "engineered_features": [
            "errorBalanceOrig", "errorBalanceDest", "is_zero_oldbalanceOrig",
            "is_zero_newbalanceOrig", "is_zero_oldbalanceDest", "is_zero_newbalanceDest",
            "amount_to_oldbalance_ratio", "is_dest_merchant", "hour_of_day",
            "day_of_week", "hour_sin", "hour_cos", "amount_log",
            "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"
        ]
    }

    metadata_path = os.path.join(output_dir, "paysim_preprocessing_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"COMPLETED in {metadata['elapsed_seconds']}s. Metadata saved to {metadata_path}\n")
    return metadata

if __name__ == "__main__":
    preprocess_paysim()
