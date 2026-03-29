"""
generate_sensor_data.py
─────────────────────────────────────────────────────────────────────────────
Synthetic IoT Sensor Data Generator

Simulates a realistic smart building / smart environment IoT deployment
with multiple sensor nodes sending time-series data.

Sensors simulated:
    - Temperature     (°C)   — with day/night cycles + anomalies
    - Humidity        (%)    — correlated with temperature
    - Air Quality     (AQI)  — pollution spikes injected
    - Motion          (bool) — occupancy pattern (work hours)
    - Power           (kWh)  — correlated with occupancy
    - CO2             (ppm)  — rises with occupancy

Author : Muhammad Hassaan Naeem
         ML Researcher | Lab Engineer @ SCAT
         github.com/muhammad-hassaan-naeem
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


def generate_sensor_data(
    days: int = 30,
    interval_minutes: int = 15,
    n_nodes: int = 4,
    anomaly_rate: float = 0.03,
) -> pd.DataFrame:
    """
    Generate synthetic IoT time-series sensor data.

    Parameters
    ----------
    days             : int   — number of days to simulate
    interval_minutes : int   — reading interval in minutes
    n_nodes          : int   — number of sensor nodes
    anomaly_rate     : float — fraction of readings that are anomalies

    Returns
    -------
    pd.DataFrame with columns:
        timestamp, node_id, temperature, humidity, air_quality,
        motion, power_kwh, co2_ppm, is_anomaly
    """
    start    = datetime(2024, 1, 1, 0, 0, 0)
    n_steps  = int(days * 24 * 60 / interval_minutes)
    timestamps = [start + timedelta(minutes=i * interval_minutes)
                  for i in range(n_steps)]

    rows = []

    node_locations = {
        1: 'Office_A',
        2: 'Office_B',
        3: 'Server_Room',
        4: 'Lobby',
    }

    for node in range(1, n_nodes + 1):
        location = node_locations.get(node, f'Zone_{node}')
        base_temp = 20 + node * 1.5   # each room slightly different baseline

        for i, ts in enumerate(timestamps):
            hour = ts.hour
            day_of_week = ts.weekday()  # 0=Mon, 6=Sun
            is_weekday  = day_of_week < 5
            is_work_hour= 8 <= hour <= 18 and is_weekday

            # ── Temperature: day/night sinusoidal cycle ────────────────────
            time_rad  = (hour / 24) * 2 * np.pi
            temp_cycle= 3 * np.sin(time_rad - np.pi / 2)
            # Server room runs hotter
            server_offset = 8 if location == 'Server_Room' else 0
            temperature = (base_temp + temp_cycle + server_offset
                           + np.random.normal(0, 0.5))

            # ── Humidity: inversely correlated with temperature ────────────
            humidity = (65 - 0.8 * (temperature - base_temp)
                        + np.random.normal(0, 2))
            humidity = np.clip(humidity, 20, 95)

            # ── Motion: probability based on occupancy pattern ────────────
            motion_prob = 0.75 if is_work_hour else 0.05
            motion      = int(np.random.random() < motion_prob)

            # ── CO2: rises with occupancy ─────────────────────────────────
            co2_base = 400
            co2_occ  = motion * np.random.randint(200, 600)
            co2      = co2_base + co2_occ + np.random.normal(0, 20)
            co2      = np.clip(co2, 350, 2000)

            # ── Air Quality Index ─────────────────────────────────────────
            aqi = (40 + motion * 15
                   + np.random.normal(0, 5))
            aqi = np.clip(aqi, 0, 200)

            # ── Power consumption ─────────────────────────────────────────
            power_base = 0.5 if location == 'Server_Room' else 0.1
            power_occ  = 0.8 if is_work_hour else 0.1
            power      = (power_base + power_occ * motion
                          + np.random.normal(0, 0.05))
            power      = np.clip(power, 0, 5)

            # ── Inject anomalies ──────────────────────────────────────────
            is_anomaly = 0
            if np.random.random() < anomaly_rate:
                is_anomaly  = 1
                anomaly_type= np.random.choice(
                    ['temp_spike', 'temp_drop', 'humidity_spike',
                     'aqi_spike', 'power_surge', 'co2_spike']
                )
                if anomaly_type == 'temp_spike':
                    temperature += np.random.uniform(8, 15)
                elif anomaly_type == 'temp_drop':
                    temperature -= np.random.uniform(6, 12)
                elif anomaly_type == 'humidity_spike':
                    humidity = min(95, humidity + np.random.uniform(25, 40))
                elif anomaly_type == 'aqi_spike':
                    aqi = min(200, aqi + np.random.uniform(80, 130))
                elif anomaly_type == 'power_surge':
                    power = min(5, power + np.random.uniform(2, 4))
                elif anomaly_type == 'co2_spike':
                    co2 = min(2000, co2 + np.random.uniform(500, 800))

            rows.append({
                'timestamp':   ts,
                'node_id':     node,
                'location':    location,
                'temperature': round(temperature, 2),
                'humidity':    round(humidity, 1),
                'air_quality': round(aqi, 1),
                'motion':      motion,
                'power_kwh':   round(power, 3),
                'co2_ppm':     round(co2, 1),
                'is_anomaly':  is_anomaly,
                'hour':        hour,
                'day_of_week': day_of_week,
                'is_work_hour':int(is_work_hour),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(['timestamp', 'node_id']).reset_index(drop=True)

    print(f"✅ Generated {len(df):,} sensor readings")
    print(f"   Nodes     : {n_nodes}")
    print(f"   Days      : {days}")
    print(f"   Interval  : {interval_minutes} min")
    print(f"   Anomalies : {df['is_anomaly'].sum()} "
          f"({df['is_anomaly'].mean()*100:.1f}%)")
    return df


if __name__ == '__main__':
    df = generate_sensor_data()
    df.to_csv('sensor_data.csv', index=False)
    print("   Saved  → sensor_data.csv")
