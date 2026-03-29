# IoT Sensor Data Analyzer

**Author:** Muhammad Hassaan Naeem  
**Role:** ML Researcher | Lab Engineer @ SCAT  
**LinkedIn:** [muhammad-hassaan-naeem](https://www.linkedin.com/in/muhammad-hassaan-naeem-b51610354/)  
**GitHub:** [github.com/muhammad-hassaan-naeem](https://github.com/muhammad-hassaan-naeem)

> Built as part of preparation for MSc IoT @ University of Salerno — bridging ML research expertise with IoT sensor analytics.

---

## What is this?

A complete Python toolkit for analyzing IoT sensor time-series data from smart building environments. Covers the full pipeline from data simulation through anomaly detection, ML prediction, and visualization.

Simulates a **4-node smart building** with 6 sensor types, then applies ML to detect anomalies, predict occupancy, forecast temperature, and estimate energy consumption.

---

## Features

### 📡 Sensor Simulation
- 4 sensor nodes (Office A, Office B, Server Room, Lobby)
- 6 sensor types: Temperature, Humidity, Air Quality (AQI), CO₂, Motion, Power
- Realistic patterns: day/night cycles, occupancy-based CO₂ rise, work-hour patterns
- Injected anomalies: temperature spikes, humidity surges, power surges, CO₂ spikes

### 🔍 Anomaly Detection (4 methods)
| Method | Type | Best for |
|---|---|---|
| Z-Score | Statistical | Normally distributed data |
| IQR (Tukey) | Statistical | Skewed distributions |
| Isolation Forest | ML-based | Multivariate, complex patterns |
| Rolling Window | Time-series | Sudden drifts and shifts |
| **Ensemble (2/4)** | Combined | Best overall performance |

### 🤖 ML Predictive Analytics
- **Occupancy prediction** — classify occupied/unoccupied from sensor readings (Random Forest, KNN, SVM, Logistic Regression)
- **Temperature forecasting** — predict next reading from lag features
- **Energy consumption** — predict power usage from context and occupancy

### 📊 12-Panel Dashboard
- Multi-sensor time series with anomaly markers
- Anomaly detection method comparison
- Sensor correlation heatmap
- Energy usage heatmap (day × hour)
- Occupancy pattern by hour
- Energy consumption by node
- Temperature distribution by node
- ML model actual vs predicted
- CO₂ distribution (occupied vs unoccupied)
- And more...

---

## Sample Output

```
╔═══════════════════════════════════════════════════════════════╗
║               IoT Sensor Data Analyzer                        ║
║          Muhammad Hassaan Naeem — SCAT Lab Engineer           ║
║        Targeting MSc IoT @ University of Salerno              ║
╚═══════════════════════════════════════════════════════════════╝

✅ Generated 11,520 sensor readings (4 nodes · 30 days · 15min)

  ANOMALY DETECTION RESULTS
  Method                  Detected   Precision    Recall      F1
  Z-Score                      219      0.9817    0.6361  0.7720
  IQR                          312      0.7340    0.6775  0.7046
  Isolation Forest             346      0.5347    0.5473  0.5409
  Ensemble (2/4)               263      0.8517    0.6627  0.7454

  Best occupancy model : Random Forest  accuracy = 1.0000
  Best temp forecast   : SVR            R² = 0.9920
  Best energy forecast : SVR            R² = 0.9788
```

---

## Installation

```bash
git clone https://github.com/muhammad-hassaan-naeem/iot-sensor-analyzer
cd iot-sensor-analyzer
pip install -r requirements.txt
```

## Usage

```bash
# Run full pipeline (default: 30 days, 4 nodes)
python main.py

# Custom parameters
python main.py --days 60 --nodes 6 --interval 5

# Use your own sensor CSV
python main.py --file my_sensors.csv

# Skip dashboard generation (faster)
python main.py --no-plot
```

### Arguments
| Argument | Description | Default |
|---|---|---|
| `--days` | Days of data to simulate | 30 |
| `--nodes` | Number of sensor nodes | 4 |
| `--interval` | Reading interval (minutes) | 15 |
| `--file` | Path to existing CSV | None |
| `--output` | Dashboard filename | `iot_dashboard.png` |
| `--no-plot` | Skip dashboard | False |

---

## Your Own CSV Format

If using real sensor data, your CSV should include:

```
timestamp,node_id,temperature,humidity,air_quality,motion,power_kwh,co2_ppm
2024-01-01 00:00:00,1,21.3,64.2,42.1,0,0.12,412.3
2024-01-01 00:15:00,1,21.5,63.8,43.0,0,0.11,408.7
```

---

## Repository Structure

```
iot-sensor-analyzer/
│
├── main.py                  # Entry point — runs full pipeline
├── generate_sensor_data.py  # Synthetic IoT data generator
├── anomaly_detection.py     # 4 anomaly detection algorithms
├── ml_predictor.py          # Occupancy, temperature, energy ML
├── dashboard.py             # 12-panel visualization dashboard
├── requirements.txt
└── README.md
```

---

## IoT Application Domains

This analyzer is applicable to:
- 🏢 Smart buildings & energy management
- 🏥 e-Health monitoring systems
- 🌱 Smart agriculture (soil, climate sensors)
- 🚗 Intelligent transportation systems
- 🏙️ Smart city infrastructure
- 🌍 Environmental monitoring

These align directly with the research focus of the [IoT Research Hub at University of Salerno](https://iotresearch.cs.unisa.it/).

---

## Requirements

```
numpy>=1.21
pandas>=1.3
matplotlib>=3.4
seaborn>=0.11
scipy>=1.7
scikit-learn>=1.0
```

---

## Related Research

The ML methodology in this project (KNN, SVM, predictive modelling) is grounded in peer-reviewed research:

- **Ain Shams Engineering Journal, Elsevier · 2024** — DOI: [10.1016/j.asej.2024.102794](https://doi.org/10.1016/j.asej.2024.102794)
- **ASCE Inspire Conference Proceedings · 2023** — DOI: [10.1061/9780784485163.016](https://doi.org/10.1061/9780784485163.016)

---

## License

MIT License — free to use, modify, and share with attribution.
