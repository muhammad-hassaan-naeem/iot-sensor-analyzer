"""
anomaly_detection.py
─────────────────────────────────────────────────────────────────────────────
IoT Anomaly Detection Module

Four detection algorithms commonly used in IoT sensor analytics:
    1. Z-Score           — statistical threshold (fast, interpretable)
    2. IQR (Tukey)       — robust to skewed distributions
    3. Isolation Forest  — ML-based, handles multivariate data
    4. Rolling Window    — detects sudden drifts in time series

Author : Muhammad Hassaan Naeem
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, precision_score, recall_score)


class AnomalyDetector:
    """
    Multi-method anomaly detector for IoT sensor time-series.

    Parameters
    ----------
    df         : pd.DataFrame — sensor data with numeric columns
    features   : list         — column names to use for detection
    true_label : str          — column name of ground truth (optional)

    Example
    -------
    >>> ad = AnomalyDetector(df, features=['temperature','humidity','co2_ppm'])
    >>> results = ad.run_all()
    >>> ad.print_report(results)
    """

    def __init__(self, df: pd.DataFrame,
                 features: list,
                 true_label: str = 'is_anomaly'):
        self.df         = df.copy()
        self.features   = features
        self.true_label = true_label
        self.scaler     = StandardScaler()
        self.X          = df[features].fillna(df[features].median())
        self.X_scaled   = self.scaler.fit_transform(self.X)
        self.y_true     = df[true_label].values if true_label in df else None

    # ── 1. Z-Score ────────────────────────────────────────────────────────────
    def zscore_detection(self, threshold: float = 3.0) -> np.ndarray:
        """
        Flag readings where any feature's z-score > threshold.
        Good for: normally distributed, univariate anomalies.
        """
        z      = np.abs((self.X - self.X.mean()) / self.X.std())
        flags  = (z > threshold).any(axis=1).astype(int)
        return flags.values

    # ── 2. IQR ────────────────────────────────────────────────────────────────
    def iqr_detection(self, multiplier: float = 1.5) -> np.ndarray:
        """
        Flag readings outside [Q1 - k*IQR, Q3 + k*IQR] for any feature.
        Good for: skewed distributions, robust to outliers.
        """
        Q1   = self.X.quantile(0.25)
        Q3   = self.X.quantile(0.75)
        IQR  = Q3 - Q1
        lower= Q1 - multiplier * IQR
        upper= Q3 + multiplier * IQR
        flags= ((self.X < lower) | (self.X > upper)).any(axis=1).astype(int)
        return flags.values

    # ── 3. Isolation Forest ───────────────────────────────────────────────────
    def isolation_forest(self, contamination: float = 0.03,
                          n_estimators: int = 100) -> np.ndarray:
        """
        ML-based multivariate anomaly detection.
        Good for: complex, high-dimensional sensor data.
        Contamination ≈ expected anomaly rate.
        """
        iso = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1,
        )
        preds = iso.fit_predict(self.X_scaled)
        # IsolationForest returns -1 for anomaly, 1 for normal
        return (preds == -1).astype(int)

    # ── 4. Rolling Window ─────────────────────────────────────────────────────
    def rolling_zscore(self, window: int = 20,
                        threshold: float = 3.0,
                        feature: str = None) -> np.ndarray:
        """
        Detect anomalies using a rolling mean/std window.
        Good for: detecting sudden drifts or shifts in time series.
        """
        col   = feature if feature else self.features[0]
        series= self.df[col].ffill()
        roll_mean = series.rolling(window=window, min_periods=3).mean()
        roll_std  = series.rolling(window=window, min_periods=3).std()
        z_roll    = np.abs((series - roll_mean) / (roll_std + 1e-8))
        flags     = (z_roll > threshold).astype(int)
        return flags.values

    # ── Run all methods ───────────────────────────────────────────────────────
    def run_all(self, contamination: float = 0.03) -> pd.DataFrame:
        """
        Run all 4 detection methods and return a results DataFrame.

        Returns
        -------
        pd.DataFrame with original data + anomaly columns for each method
        """
        result = self.df.copy()
        result['anomaly_zscore']  = self.zscore_detection()
        result['anomaly_iqr']     = self.iqr_detection()
        result['anomaly_isoforest']= self.isolation_forest(contamination)
        result['anomaly_rolling'] = self.rolling_zscore(
            feature=self.features[0])

        # Ensemble — flag if 2+ methods agree
        ensemble_cols = ['anomaly_zscore', 'anomaly_iqr',
                         'anomaly_isoforest', 'anomaly_rolling']
        result['anomaly_ensemble'] = (
            result[ensemble_cols].sum(axis=1) >= 2
        ).astype(int)

        return result

    # ── Evaluation metrics ────────────────────────────────────────────────────
    def evaluate(self, predictions: np.ndarray,
                  method_name: str = 'Model') -> dict:
        """
        Compare predictions against ground truth labels.

        Returns
        -------
        dict with precision, recall, f1, confusion matrix
        """
        if self.y_true is None:
            return {}
        return {
            'method':    method_name,
            'precision': round(precision_score(
                             self.y_true, predictions,
                             zero_division=0), 4),
            'recall':    round(recall_score(
                             self.y_true, predictions,
                             zero_division=0), 4),
            'f1':        round(f1_score(
                             self.y_true, predictions,
                             zero_division=0), 4),
            'detected':  int(predictions.sum()),
            'true_total':int(self.y_true.sum()),
        }

    # ── Print report ──────────────────────────────────────────────────────────
    def print_report(self, result_df: pd.DataFrame) -> None:
        """Print a formatted anomaly detection comparison table."""
        print("\n" + "="*65)
        print("  ANOMALY DETECTION RESULTS")
        print("="*65)
        methods = {
            'Z-Score':         'anomaly_zscore',
            'IQR':             'anomaly_iqr',
            'Isolation Forest':'anomaly_isoforest',
            'Rolling Window':  'anomaly_rolling',
            'Ensemble (2/4)':  'anomaly_ensemble',
        }
        print(f"\n  {'Method':<22} {'Detected':>9}  "
              f"{'Precision':>10}  {'Recall':>8}  {'F1':>6}")
        print(f"  {'-'*22} {'-'*9}  {'-'*10}  {'-'*8}  {'-'*6}")

        for name, col in methods.items():
            if col not in result_df.columns:
                continue
            preds  = result_df[col].values
            metrics= self.evaluate(preds, name)
            if metrics:
                print(f"  {name:<22} {metrics['detected']:>9}  "
                      f"{metrics['precision']:>10.4f}  "
                      f"{metrics['recall']:>8.4f}  "
                      f"{metrics['f1']:>6.4f}")
            else:
                print(f"  {name:<22} {int(preds.sum()):>9}  "
                      f"{'N/A':>10}  {'N/A':>8}  {'N/A':>6}")

        if self.y_true is not None:
            print(f"\n  Ground truth anomalies: {self.y_true.sum()}")
        print("="*65)
