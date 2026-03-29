"""
ml_predictor.py
─────────────────────────────────────────────────────────────────────────────
IoT Predictive Analytics Module

Uses ML to predict sensor values and classify occupancy/events
from IoT time-series features.

Tasks:
    1. Occupancy Prediction    — predict motion/occupancy from sensor readings
    2. Temperature Forecasting — predict next temperature reading
    3. Energy Consumption      — predict power usage from context features
    4. Anomaly Classification  — classify anomaly type from sensor patterns

Author : Muhammad Hassaan Naeem
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, r2_score,
                              mean_squared_error, classification_report)
import warnings
warnings.filterwarnings('ignore')


class IoTPredictor:
    """
    ML-based predictor for IoT sensor data.

    Parameters
    ----------
    df : pd.DataFrame — preprocessed sensor data

    Example
    -------
    >>> predictor = IoTPredictor(df)
    >>> predictor.predict_occupancy()
    >>> predictor.predict_temperature()
    >>> predictor.predict_energy()
    """

    def __init__(self, df: pd.DataFrame):
        self.df     = df.copy()
        self.scaler = StandardScaler()
        self._add_features()

    def _add_features(self):
        """Add time-based and lag features for ML."""
        df = self.df
        # Lag features — previous reading value
        for col in ['temperature', 'humidity', 'co2_ppm', 'power_kwh']:
            if col in df.columns:
                df[f'{col}_lag1'] = df.groupby('node_id')[col].shift(1)
                df[f'{col}_lag2'] = df.groupby('node_id')[col].shift(2)
                df[f'{col}_roll3']= (df.groupby('node_id')[col]
                                      .transform(lambda x: x.rolling(3).mean()))

        # Time features
        if 'timestamp' in df.columns:
            df['hour']    = pd.to_datetime(df['timestamp']).dt.hour
            df['minute']  = pd.to_datetime(df['timestamp']).dt.minute
            df['weekday'] = pd.to_datetime(df['timestamp']).dt.weekday
            df['is_weekend'] = (df['weekday'] >= 5).astype(int)

        self.df = df.dropna().reset_index(drop=True)

    # ── 1. Occupancy Prediction ───────────────────────────────────────────────
    def predict_occupancy(self) -> dict:
        """
        Predict occupancy (motion) from sensor readings.
        Binary classification: 0=unoccupied, 1=occupied.
        """
        feature_cols = [
            'temperature', 'humidity', 'co2_ppm', 'air_quality',
            'power_kwh', 'hour', 'weekday', 'is_weekend',
            'temperature_lag1', 'co2_ppm_lag1', 'power_kwh_lag1',
        ]
        feature_cols = [c for c in feature_cols if c in self.df.columns]

        X = self.df[feature_cols].values
        y = self.df['motion'].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        models = {
            'Random Forest':  RandomForestClassifier(
                                n_estimators=100, random_state=42, n_jobs=-1),
            'KNN':            KNeighborsClassifier(n_neighbors=7),
            'SVM':            SVC(kernel='rbf', C=1.0, random_state=42),
            'Logistic Reg':   LogisticRegression(max_iter=500, random_state=42),
        }

        results = {}
        print("\n── Occupancy Prediction ─────────────────────────────────────")
        print(f"  Features: {len(feature_cols)}  |  "
              f"Train: {len(X_tr)}  |  Test: {len(X_te)}")
        print(f"\n  {'Model':<18} {'Accuracy':>10}  {'CV Mean':>9}  {'CV Std':>8}")
        print(f"  {'-'*18} {'-'*10}  {'-'*9}  {'-'*8}")

        for name, model in models.items():
            model.fit(X_tr_s, y_tr)
            acc = accuracy_score(y_te, model.predict(X_te_s))
            cv  = cross_val_score(model, X_tr_s, y_tr,
                                   cv=5, scoring='accuracy')
            results[name] = {
                'model': model, 'scaler': sc,
                'accuracy': round(acc, 4),
                'cv_mean':  round(cv.mean(), 4),
                'cv_std':   round(cv.std(), 4),
            }
            print(f"  {name:<18} {acc:>10.4f}  "
                  f"{cv.mean():>9.4f}  {cv.std():>8.4f}")

        best = max(results, key=lambda m: results[m]['accuracy'])
        print(f"\n  ⭐ Best model: {best} "
              f"(accuracy={results[best]['accuracy']:.4f})")
        return results

    # ── 2. Temperature Forecasting ────────────────────────────────────────────
    def predict_temperature(self) -> dict:
        """
        Predict next temperature reading from previous values.
        Regression task.
        """
        feature_cols = [
            'temperature_lag1', 'temperature_lag2', 'temperature_roll3',
            'humidity_lag1', 'co2_ppm_lag1',
            'hour', 'weekday', 'is_weekend', 'node_id',
        ]
        feature_cols = [c for c in feature_cols if c in self.df.columns]

        X = self.df[feature_cols].values
        y = self.df['temperature'].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42)
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        models = {
            'Random Forest': RandomForestRegressor(
                               n_estimators=100, random_state=42, n_jobs=-1),
            'KNN':           KNeighborsRegressor(n_neighbors=7),
            'SVR':           SVR(kernel='rbf', C=1.0),
            'Linear Reg':    LinearRegression(),
        }

        results = {}
        print("\n── Temperature Forecasting ──────────────────────────────────")
        print(f"  Features: {len(feature_cols)}  |  "
              f"Train: {len(X_tr)}  |  Test: {len(X_te)}")
        print(f"\n  {'Model':<18} {'R²':>8}  {'RMSE':>8}  {'CV R²':>8}")
        print(f"  {'-'*18} {'-'*8}  {'-'*8}  {'-'*8}")

        for name, model in models.items():
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
            r2     = r2_score(y_te, y_pred)
            rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
            cv     = cross_val_score(model, X_tr_s, y_tr,
                                      cv=5, scoring='r2')
            results[name] = {
                'model': model, 'scaler': sc,
                'r2': round(r2, 4), 'rmse': round(rmse, 4),
                'cv_r2': round(cv.mean(), 4),
                'y_pred': y_pred, 'y_test': y_te,
            }
            print(f"  {name:<18} {r2:>8.4f}  {rmse:>8.4f}  "
                  f"{cv.mean():>8.4f}")

        best = max(results, key=lambda m: results[m]['r2'])
        print(f"\n  ⭐ Best model: {best} (R²={results[best]['r2']:.4f})")
        return results

    # ── 3. Energy Consumption Prediction ─────────────────────────────────────
    def predict_energy(self) -> dict:
        """
        Predict power consumption from occupancy and sensor context.
        """
        feature_cols = [
            'motion', 'temperature', 'co2_ppm', 'hour',
            'weekday', 'is_weekend', 'node_id',
            'power_kwh_lag1', 'power_kwh_lag2', 'power_kwh_roll3',
        ]
        feature_cols = [c for c in feature_cols if c in self.df.columns]

        X = self.df[feature_cols].values
        y = self.df['power_kwh'].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42)
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        models = {
            'Random Forest': RandomForestRegressor(
                               n_estimators=100, random_state=42, n_jobs=-1),
            'KNN':           KNeighborsRegressor(n_neighbors=7),
            'SVR':           SVR(kernel='rbf', C=1.0),
            'Linear Reg':    LinearRegression(),
        }

        results = {}
        print("\n── Energy Consumption Prediction ────────────────────────────")
        print(f"  Features: {len(feature_cols)}  |  "
              f"Train: {len(X_tr)}  |  Test: {len(X_te)}")
        print(f"\n  {'Model':<18} {'R²':>8}  {'RMSE':>8}  {'CV R²':>8}")
        print(f"  {'-'*18} {'-'*8}  {'-'*8}  {'-'*8}")

        for name, model in models.items():
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
            r2     = r2_score(y_te, y_pred)
            rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
            cv     = cross_val_score(model, X_tr_s, y_tr,
                                      cv=5, scoring='r2')
            results[name] = {
                'model': model, 'scaler': sc,
                'r2': round(r2, 4), 'rmse': round(rmse, 4),
                'cv_r2': round(cv.mean(), 4),
                'y_pred': y_pred, 'y_test': y_te,
            }
            print(f"  {name:<18} {r2:>8.4f}  {rmse:>8.4f}  "
                  f"{cv.mean():>8.4f}")

        best = max(results, key=lambda m: results[m]['r2'])
        print(f"\n  ⭐ Best model: {best} (R²={results[best]['r2']:.4f})")
        return results
