"""
Credit Card Fraud Detection Dataset Preprocessing Pipeline
==========================================================
Source: d:/ITP/Datasets/Credit Card Fraud Detection Dataset/creditcard.csv

Features:
- Time: seconds elapsed between each transaction and the first transaction.
- V1 to V28: Principal components obtained with PCA.
- Amount: Transaction amount.
- Class: 1 for fraud, 0 for legitimate.

Preprocessing Steps:
1. Data integrity checks (missing values, types, duplicate handling).
2. Temporal feature engineering:
   - Hour of day: (Time // 3600) % 24
   - Day of transaction: Time // 86400
   - Cyclical hour encodings (sin, cos)
3. Amount transformation:
   - Log-transformed amount: log1p(Amount)
4. Train/Validation/Test Split:
   - Stratified splitting (70% train, 15% val, 15% test) to maintain class ratio.
5. Strict Leakage-Free Scaling:
   - RobustScaler fit ONLY on the training split, applied to train, val, and test.
   - Scaled features: Amount, Amount_log, Time.
6. Export:
   - Parquet and CSV files for train, val, test, and full processed sets.
   - Metadata JSON with summary statistics, scaler parameters, and class distribution.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def preprocess_credit_card(
    input_path: str = None,
    output_dir: str = None,
    remove_duplicates: bool = True,
    random_state: int = 42
):
    if input_path is None:
        input_path = os.path.join(BASE_DIR, "Datasets", "Credit Card Fraud Detection Dataset", "creditcard.csv")
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "processed_datasets", "Credit_Card_Fraud")
    print("=" * 70)
    print("STARTING CREDIT CARD FRAUD PREPROCESSING PIPELINE")
    print("=" * 70)
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Raw Data
    print(f"[1/6] Loading raw dataset from: {input_path}")
    df = pd.read_csv(input_path)
    initial_rows, initial_cols = df.shape
    print(f"      Initial shape: {initial_rows:,} rows, {initial_cols} columns")

    # 2. Data Cleaning & Integrity Check
    print("[2/6] Performing data integrity checks...")
    missing_counts = df.isnull().sum().to_dict()
    total_missing = sum(missing_counts.values())
    print(f"      Total missing values: {total_missing}")

    duplicate_count = df.duplicated().sum()
    print(f"      Duplicate rows identified: {duplicate_count:,}")

    if remove_duplicates and duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"      Dropped {duplicate_count:,} duplicate rows. Remaining: {len(df):,}")

    # 3. Feature Engineering
    print("[3/6] Engineering temporal and financial features...")
    # Hour of day (0-23)
    df["hour_of_day"] = ((df["Time"] // 3600) % 24).astype(int)
    # Day (0 or 1 for 48h dataset)
    df["day_index"] = (df["Time"] // 86400).astype(int)
    # Cyclical hour encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24.0)
    # Log-transformed amount for heavy-tailed distribution
    df["amount_log"] = np.log1p(df["Amount"])

    # 4. Stratified Train / Validation / Test Splitting
    print("[4/6] Performing Stratified Train / Validation / Test Split (70/15/15)...")
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # First split: 70% train, 30% temp (for val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    # Second split: split temp into 50/50 -> 15% val, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    print(f"      Train set: {len(X_train):,} samples (Frauds: {y_train.sum():,}, {y_train.mean():.4%})")
    print(f"      Val set:   {len(X_val):,} samples (Frauds: {y_val.sum():,}, {y_val.mean():.4%})")
    print(f"      Test set:  {len(X_test):,} samples (Frauds: {y_test.sum():,}, {y_test.mean():.4%})")

    # 5. Strict Leakage-Free Scaling
    print("[5/6] Fitting scalers strictly on Training Split...")
    # RobustScaler for Amount (handles extreme fraud values without distortion)
    amount_scaler = RobustScaler()
    X_train["scaled_amount"] = amount_scaler.fit_transform(X_train[["Amount"]])
    X_val["scaled_amount"] = amount_scaler.transform(X_val[["Amount"]])
    X_test["scaled_amount"] = amount_scaler.transform(X_test[["Amount"]])

    # RobustScaler for Time
    time_scaler = RobustScaler()
    X_train["scaled_time"] = time_scaler.fit_transform(X_train[["Time"]])
    X_val["scaled_time"] = time_scaler.transform(X_val[["Time"]])
    X_test["scaled_time"] = time_scaler.transform(X_test[["Time"]])

    # StandardScaler for Amount_log
    log_scaler = StandardScaler()
    X_train["scaled_amount_log"] = log_scaler.fit_transform(X_train[["amount_log"]])
    X_val["scaled_amount_log"] = log_scaler.transform(X_val[["amount_log"]])
    X_test["scaled_amount_log"] = log_scaler.transform(X_test[["amount_log"]])

    # Reattach Target
    train_df = X_train.copy()
    train_df["Class"] = y_train

    val_df = X_val.copy()
    val_df["Class"] = y_val

    test_df = X_test.copy()
    test_df["Class"] = y_test

    full_processed_df = pd.concat([train_df, val_df, test_df], axis=0).reset_index(drop=True)

    # 6. Export Datasets & Metadata
    print(f"[6/6] Saving processed datasets and metadata to: {output_dir}")
    
    # Save Parquet
    train_df.to_parquet(os.path.join(output_dir, "creditcard_train.parquet"), index=False)
    val_df.to_parquet(os.path.join(output_dir, "creditcard_val.parquet"), index=False)
    test_df.to_parquet(os.path.join(output_dir, "creditcard_test.parquet"), index=False)
    full_processed_df.to_parquet(os.path.join(output_dir, "creditcard_full_processed.parquet"), index=False)

    # Save CSV
    train_df.to_csv(os.path.join(output_dir, "creditcard_train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "creditcard_val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "creditcard_test.csv"), index=False)
    full_processed_df.to_csv(os.path.join(output_dir, "creditcard_full_processed.csv"), index=False)

    # Metadata & Statistics
    metadata = {
        "dataset_name": "Credit Card Fraud Detection Dataset",
        "source_file": input_path,
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "initial_rows": int(initial_rows),
        "initial_columns": int(initial_cols),
        "duplicates_removed": int(duplicate_count) if remove_duplicates else 0,
        "processed_total_rows": int(len(full_processed_df)),
        "processed_total_columns": int(full_processed_df.shape[1]),
        "feature_list": list(full_processed_df.columns),
        "target_column": "Class",
        "splits": {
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
        "scaler_parameters": {
            "amount_robust_center": float(amount_scaler.center_[0]),
            "amount_robust_scale": float(amount_scaler.scale_[0]),
            "time_robust_center": float(time_scaler.center_[0]),
            "time_robust_scale": float(time_scaler.scale_[0]),
            "amount_log_standard_mean": float(log_scaler.mean_[0]),
            "amount_log_standard_var": float(log_scaler.var_[0])
        }
    }

    metadata_path = os.path.join(output_dir, "creditcard_preprocessing_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"COMPLETED in {metadata['elapsed_seconds']}s. Metadata saved to {metadata_path}\n")
    return metadata

if __name__ == "__main__":
    preprocess_credit_card()
