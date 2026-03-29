"""
main.py
─────────────────────────────────────────────────────────────────────────────
IoT Sensor Data Analyzer — Main Entry Point

Run this file to execute the complete analysis pipeline:
    1. Generate synthetic IoT sensor data
    2. Detect anomalies using 4 ML methods
    3. Predict occupancy, temperature, and energy consumption
    4. Generate a 12-panel dashboard PNG
    5. Print a full console summary report

Usage:
    python main.py                          # default 30 days
    python main.py --days 60 --nodes 6     # custom parameters
    python main.py --file my_sensors.csv   # use your own CSV data

Author : Muhammad Hassaan Naeem
         ML Researcher | Lab Engineer @ SCAT
         github.com/muhammad-hassaan-naeem
         Targeting MSc IoT — University of Salerno
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import os
import time
import pandas as pd
import numpy as np

from generate_sensor_data import generate_sensor_data
from anomaly_detection     import AnomalyDetector
from ml_predictor          import IoTPredictor
from dashboard             import generate_dashboard


def print_header():
    print("\n" + "╔" + "═"*63 + "╗")
    print("║" + " "*15 + "IoT Sensor Data Analyzer" + " "*24 + "║")
    print("║" + " "*10 + "Muhammad Hassaan Naeem — SCAT Lab Engineer" + " "*11 + "║")
    print("║" + " "*8 + "Targeting MSc IoT @ University of Salerno" + " "*13 + "║")
    print("╚" + "═"*63 + "╝\n")


def print_data_summary(df: pd.DataFrame):
    print("="*65)
    print("  DATASET SUMMARY")
    print("="*65)
    print(f"  Total readings : {len(df):,}")
    print(f"  Sensor nodes   : {df['node_id'].nunique()}")
    print(f"  Date range     : {df['timestamp'].min().strftime('%Y-%m-%d')} "
          f"→ {df['timestamp'].max().strftime('%Y-%m-%d')}")
    print(f"  Anomalies      : {df['is_anomaly'].sum():,} "
          f"({df['is_anomaly'].mean()*100:.1f}%)")
    print(f"\n  Sensor statistics:")
    cols = ['temperature', 'humidity', 'air_quality', 'co2_ppm', 'power_kwh']
    print(f"  {'Sensor':<16} {'Mean':>7}  {'Std':>7}  "
          f"{'Min':>7}  {'Max':>7}")
    print(f"  {'-'*16} {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}")
    for col in cols:
        if col in df.columns:
            print(f"  {col:<16} {df[col].mean():>7.2f}  "
                  f"{df[col].std():>7.2f}  "
                  f"{df[col].min():>7.2f}  "
                  f"{df[col].max():>7.2f}")
    print("="*65)


def main():
    parser = argparse.ArgumentParser(
        description='IoT Sensor Data Analyzer'
    )
    parser.add_argument('--days',    type=int,   default=30,
                        help='Days of data to simulate (default: 30)')
    parser.add_argument('--nodes',   type=int,   default=4,
                        help='Number of sensor nodes (default: 4)')
    parser.add_argument('--interval',type=int,   default=15,
                        help='Sensor reading interval in minutes (default: 15)')
    parser.add_argument('--file',    type=str,   default=None,
                        help='Path to existing CSV sensor file (skips generation)')
    parser.add_argument('--output',  type=str,   default='iot_dashboard.png',
                        help='Output dashboard filename')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip dashboard generation')
    args = parser.parse_args()

    print_header()
    t0 = time.time()

    # ── STEP 1: Load or generate sensor data ──────────────────────────────────
    print("STEP 1 — Sensor Data")
    print("-" * 40)
    if args.file and os.path.exists(args.file):
        print(f"  Loading from: {args.file}")
        df = pd.read_csv(args.file, parse_dates=['timestamp'])
    else:
        print(f"  Generating {args.days} days of data "
              f"({args.nodes} nodes, {args.interval}min intervals)...")
        df = generate_sensor_data(
            days=args.days,
            interval_minutes=args.interval,
            n_nodes=args.nodes,
        )
        df.to_csv('sensor_data.csv', index=False)
        print("  Saved → sensor_data.csv")

    print_data_summary(df)

    # ── STEP 2: Anomaly Detection ─────────────────────────────────────────────
    print("\nSTEP 2 — Anomaly Detection")
    print("-" * 40)
    features = ['temperature', 'humidity', 'air_quality', 'co2_ppm', 'power_kwh']
    features = [f for f in features if f in df.columns]

    detector   = AnomalyDetector(df, features=features)
    anomaly_df = detector.run_all(contamination=0.03)
    detector.print_report(anomaly_df)

    # ── STEP 3: ML Prediction ─────────────────────────────────────────────────
    print("\nSTEP 3 — ML Predictive Analytics")
    print("-" * 40)
    predictor      = IoTPredictor(df)
    occ_results    = predictor.predict_occupancy()
    temp_results   = predictor.predict_temperature()
    energy_results = predictor.predict_energy()

    # ── STEP 4: Dashboard ─────────────────────────────────────────────────────
    if not args.no_plot:
        print("\nSTEP 4 — Generating Dashboard")
        print("-" * 40)
        generate_dashboard(
            df         = df,
            anomaly_df = anomaly_df,
            temp_pred  = temp_results,
            save_path  = args.output,
        )

    # ── STEP 5: Final Summary ─────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  ANALYSIS COMPLETE  ({elapsed:.1f}s)")
    print(f"{'='*65}")

    # Best models
    best_occ  = max(occ_results,    key=lambda m: occ_results[m]['accuracy'])
    best_temp = max(temp_results,   key=lambda m: temp_results[m]['r2'])
    best_enrg = max(energy_results, key=lambda m: energy_results[m]['r2'])

    print(f"\n  Best occupancy model  : {best_occ:<20} "
          f"accuracy = {occ_results[best_occ]['accuracy']:.4f}")
    print(f"  Best temp forecast    : {best_temp:<20} "
          f"R² = {temp_results[best_temp]['r2']:.4f}")
    print(f"  Best energy forecast  : {best_enrg:<20} "
          f"R² = {energy_results[best_enrg]['r2']:.4f}")

    ens_detected = anomaly_df['anomaly_ensemble'].sum()
    true_total   = anomaly_df['is_anomaly'].sum()
    print(f"\n  Anomalies (ground truth)  : {true_total}")
    print(f"  Anomalies (ensemble ML)   : {ens_detected}")

    if not args.no_plot:
        print(f"\n  Dashboard → {args.output}")
    print(f"  Data CSV  → sensor_data.csv")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()
