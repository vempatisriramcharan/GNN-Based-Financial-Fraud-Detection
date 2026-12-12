"""
Tabular Baseline Models for Financial Fraud Detection
=====================================================
Implements non-graph baselines evaluated on identical splits and tabular features:
1. Logistic Regression
2. Random Forest
3. Gradient Boosted Decision Trees (HistGradientBoosting / XGBoost)
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier


class TabularBaselines:
    """
    Factory and runner for standard tabular machine learning models.
    Configured specifically for severe class imbalance.
    """

    @staticmethod
    def train_logistic_regression(
        X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
    ) -> LogisticRegression:
        """
        L2-regularized Logistic Regression with class-weight balancing.
        """
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state
        )
        model.fit(X_train, y_train)
        return model

    @staticmethod
    def train_random_forest(
        X_train: np.ndarray, y_train: np.ndarray, n_estimators: int = 100, random_state: int = 42
    ) -> RandomForestClassifier:
        """
        Random Forest with balanced subsampling.
        """
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            max_depth=12,
            n_jobs=-1,
            random_state=random_state
        )
        model.fit(X_train, y_train)
        return model

    @staticmethod
    def train_gradient_boosting(
        X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
    ) -> HistGradientBoostingClassifier:
        """
        Histogram-based Gradient Boosting (XGBoost/LightGBM equivalent in scikit-learn).
        """
        model = HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=150,
            learning_rate=0.08,
            max_depth=8,
            random_state=random_state
        )
        model.fit(X_train, y_train)
        return model
