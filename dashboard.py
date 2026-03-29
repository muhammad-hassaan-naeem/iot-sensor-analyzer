"""
dashboard.py
─────────────────────────────────────────────────────────────────────────────
IoT Sensor Data Analyzer — Complete Dashboard

Generates a comprehensive 12-panel analysis dashboard from IoT sensor data.

Panels:
  1.  Multi-sensor time series (temperature, humidity, CO2, power)
  2.  Anomaly timeline — detected vs ground truth
  3.  Sensor correlation heatmap
  4.  Daily usage heatmap (hour × day)
  5.  Occupancy pattern (motion by hour)
  6.  Energy consumption by node
  7.  Node comparison — box plots
  8.  Anomaly method comparison — bar chart
  9.  Temperature forecast (actual vs predicted)
  10. CO2 vs occupancy scatter
  11. Power vs hour (line + confidence band)
  12. Sensor health — data quality summary

Author : Muhammad Hassaan Naeem
         ML Researcher | Lab Engineer @ SCAT
         github.com/muhammad-hassaan-naeem
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Style ─────────────────────────────────────────────────────────────────────
DARK = {
    'bg':      '#0d1117', 'surface': '#161b22',
    'surface2':'#1f2937', 'border':  '#30363d',
    'text':    '#f0f6fc', 'muted':   '#8b949e',
    'dim':     '#484f58',
    'green':   '#2ea043', 'blue':    '#388bfd',
    'red':     '#f85149', 'yellow':  '#d29922',
    'purple':  '#bc8cff', 'teal':    '#39d353',
    'orange':  '#e3b341',
}
NODE_COLORS = ['#388bfd', '#2ea043', '#f85149', '#d29922']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'axes.facecolor': DARK['surface'], 'figure.facecolor': DARK['bg'],
    'axes.edgecolor': DARK['border'], 'axes.labelcolor': DARK['muted'],
    'axes.titlecolor': DARK['text'], 'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'xtick.color': DARK['muted'], 'ytick.color': DARK['muted'],
    'text.color': DARK['muted'], 'grid.color': DARK['border'],
    'grid.alpha': 0.4, 'grid.linestyle': '--',
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.facecolor': DARK['surface'], 'legend.edgecolor': DARK['border'],
    'legend.labelcolor': DARK['text'], 'legend.fontsize': 7.5,
})


def sp(ax):
    """Apply dark spine styling."""
    for spine in ax.spines.values():
        spine.set_edgecolor(DARK['border'])


def generate_dashboard(df: pd.DataFrame,
                        anomaly_df: pd.DataFrame,
                        temp_pred: dict,
                        save_path: str = 'iot_dashboard.png'):
    """
    Generate the full 12-panel IoT dashboard.

    Parameters
    ----------
    df         : raw sensor DataFrame
    anomaly_df : DataFrame with anomaly detection columns
    temp_pred  : dict from IoTPredictor.predict_temperature()
    save_path  : output file path
    """
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    node1 = df[df['node_id'] == 1].copy()

    fig = plt.figure(figsize=(26, 20), facecolor=DARK['bg'])
    fig.suptitle(
        'IoT Smart Building — Sensor Analytics Dashboard\n'
        'Muhammad Hassaan Naeem  ·  github.com/muhammad-hassaan-naeem  ·  '
        'Targeting MSc IoT @ University of Salerno',
        fontsize=13, fontweight='bold',
        color=DARK['text'], y=0.985
    )

    gs = gridspec.GridSpec(
        4, 3, figure=fig,
        hspace=0.50, wspace=0.35,
        top=0.960, bottom=0.04,
        left=0.06, right=0.97
    )

    # ── PANEL 1: Multi-sensor time series ────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])   # Full width
    sample = node1.iloc[::2].head(200)   # Downsample for clarity
    ts     = sample['timestamp']

    ax1_t = ax1
    ax1_h = ax1.twinx()
    ax1_c = ax1.twinx()
    ax1_c.spines['right'].set_position(('axes', 1.05))

    l1, = ax1_t.plot(ts, sample['temperature'], color=DARK['red'],
                      linewidth=1.4, label='Temperature (°C)', alpha=0.9)
    l2, = ax1_h.plot(ts, sample['humidity'], color=DARK['blue'],
                      linewidth=1.2, label='Humidity (%)', alpha=0.7,
                      linestyle='--')
    l3, = ax1_c.plot(ts, sample['co2_ppm'], color=DARK['purple'],
                      linewidth=1.0, label='CO₂ (ppm)', alpha=0.6,
                      linestyle=':')

    # Mark anomalies
    anoms = sample[sample['is_anomaly'] == 1]
    ax1_t.scatter(anoms['timestamp'], anoms['temperature'],
                   color=DARK['orange'], s=40, zorder=5,
                   label='Anomaly', marker='x', linewidths=2)

    ax1_t.set_ylabel('Temperature (°C)', color=DARK['red'])
    ax1_h.set_ylabel('Humidity (%)',     color=DARK['blue'])
    ax1_c.set_ylabel('CO₂ (ppm)',        color=DARK['purple'])
    for a in [ax1_t, ax1_h, ax1_c]:
        a.tick_params(colors=DARK['muted'])
        a.spines['bottom'].set_color(DARK['border'])
        a.spines['left'].set_color(DARK['border'])
        a.spines['right'].set_color(DARK['border'])
        a.spines['top'].set_visible(False)
    ax1_t.set_facecolor(DARK['surface'])
    ax1_t.grid(True, color=DARK['border'], alpha=0.3)
    ax1_t.set_title('Node 1 — Multi-Sensor Time Series (Temperature · Humidity · CO₂)')
    ax1_t.legend(handles=[l1, l2, l3,
                  mpatches.Patch(color=DARK['orange'], label='Anomaly')],
                  loc='upper right', ncol=4)

    # ── PANEL 2: Anomaly timeline ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    methods = ['anomaly_zscore', 'anomaly_iqr',
               'anomaly_isoforest', 'anomaly_rolling', 'anomaly_ensemble']
    method_labels = ['Z-Score', 'IQR', 'Iso Forest', 'Rolling', 'Ensemble']
    adf = anomaly_df[anomaly_df['node_id'] == 1].iloc[::4].head(200)
    ts2 = adf['timestamp'] if 'timestamp' in adf.columns else range(len(adf))

    colors_m = [DARK['blue'], DARK['green'], DARK['purple'],
                DARK['yellow'], DARK['red']]
    for i, (m, lbl, c) in enumerate(zip(methods, method_labels, colors_m)):
        if m in adf.columns:
            y_off = i * 1.2
            detected = adf[adf[m] == 1]
            ax2.scatter(detected.index if hasattr(ts2, '__iter__')
                        else list(range(len(detected))),
                        [y_off] * len(detected),
                        color=c, s=15, alpha=0.8, marker='|', linewidths=1.5)
            ax2.set_yticks(np.arange(len(methods)) * 1.2)
            ax2.set_yticklabels(method_labels, fontsize=7.5)

    # Ground truth
    truth = adf[adf['is_anomaly'] == 1]
    ax2.scatter(truth.index, [-1.2] * len(truth),
                color=DARK['orange'], s=15, alpha=0.9,
                marker='|', linewidths=1.5, label='Ground Truth')
    ax2.set_yticks([-1.2] + list(np.arange(len(methods)) * 1.2))
    ax2.set_yticklabels(['Truth'] + method_labels, fontsize=7.5)
    ax2.set_title('Anomaly Detection — Method Comparison')
    ax2.set_xlabel('Reading index')
    sp(ax2)

    # ── PANEL 3: Correlation heatmap ──────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    sensor_cols = ['temperature', 'humidity', 'air_quality',
                   'co2_ppm', 'power_kwh', 'motion']
    corr = df[sensor_cols].corr()
    cmap_c = sns.diverging_palette(10, 130, s=85, l=45, as_cmap=True)
    sns.heatmap(corr, ax=ax3, annot=True, fmt='.2f',
                cmap=cmap_c, center=0, vmin=-1, vmax=1,
                linewidths=0.6, linecolor=DARK['bg'],
                annot_kws={'size': 8, 'color': DARK['text']},
                cbar=False,
                xticklabels=['Temp', 'Hum', 'AQI', 'CO₂', 'Power', 'Motion'],
                yticklabels=['Temp', 'Hum', 'AQI', 'CO₂', 'Power', 'Motion'])
    ax3.set_facecolor(DARK['surface'])
    ax3.set_title('Sensor Correlation Matrix')
    ax3.tick_params(colors=DARK['muted'], rotation=30, labelsize=7.5)

    # ── PANEL 4: Daily usage heatmap ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['weekday'] = pd.to_datetime(df['timestamp']).dt.weekday
    pivot = df.groupby(['weekday', 'hour'])['power_kwh'].mean().unstack()
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    cmap_h = sns.color_palette('YlOrRd', as_cmap=True)
    sns.heatmap(pivot, ax=ax4, cmap=cmap_h,
                linewidths=0.3, linecolor=DARK['bg'],
                yticklabels=day_names[:len(pivot)],
                cbar_kws={'shrink': 0.7, 'label': 'kWh'})
    ax4.set_facecolor(DARK['surface'])
    ax4.set_title('Energy Usage Heatmap (Day × Hour)')
    ax4.set_xlabel('Hour of day')
    ax4.set_ylabel('')
    ax4.tick_params(colors=DARK['muted'], labelsize=7.5)

    # ── PANEL 5: Occupancy by hour ────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    occ_hourly = df.groupby('hour')['motion'].mean() * 100
    bars = ax5.bar(occ_hourly.index, occ_hourly.values,
                    color=[DARK['green'] if v > 50 else DARK['surface2']
                           for v in occ_hourly.values],
                    edgecolor=DARK['bg'], linewidth=0.6, width=0.8)
    ax5.axhline(50, color=DARK['dim'], linewidth=1, linestyle=':')
    ax5.set_xlabel('Hour of day')
    ax5.set_ylabel('Occupancy probability (%)')
    ax5.set_title('Occupancy Pattern by Hour')
    ax5.set_xlim(-0.5, 23.5)
    ax5.set_ylim(0, 100)
    sp(ax5)
    ax5.grid(axis='y', alpha=0.3)

    # ── PANEL 6: Energy by node ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    node_energy = df.groupby('node_id')['power_kwh'].agg(['mean', 'std'])
    x_pos = np.arange(len(node_energy))
    bars6 = ax6.bar(x_pos, node_energy['mean'],
                     yerr=node_energy['std'],
                     color=NODE_COLORS[:len(node_energy)],
                     edgecolor=DARK['bg'], linewidth=0.8, width=0.55,
                     error_kw=dict(ecolor=DARK['muted'], capsize=3))
    for bar, val in zip(bars6, node_energy['mean']):
        ax6.text(bar.get_x() + bar.get_width()/2,
                  val + node_energy['std'].max() * 0.1,
                  f'{val:.3f}', ha='center', fontsize=8,
                  color=DARK['text'], fontweight='bold')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels([f'Node {i}' for i in node_energy.index])
    ax6.set_ylabel('Mean power (kWh)')
    ax6.set_title('Energy Consumption by Node (Mean ± SD)')
    sp(ax6)
    ax6.grid(axis='y', alpha=0.3)

    # ── PANEL 7: Node box plots ───────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    node_ids = sorted(df['node_id'].unique())
    box_data = [df[df['node_id'] == n]['temperature'].values
                for n in node_ids]
    bp = ax7.boxplot(box_data, patch_artist=True,
                      medianprops=dict(color=DARK['text'], linewidth=2),
                      whiskerprops=dict(color=DARK['muted']),
                      capprops=dict(color=DARK['muted']),
                      flierprops=dict(marker='o', markerfacecolor=DARK['dim'],
                                      markersize=2, alpha=0.4))
    for patch, color in zip(bp['boxes'], NODE_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax7.set_xticks(range(1, len(node_ids)+1))
    ax7.set_xticklabels([f'Node {n}' for n in node_ids])
    ax7.set_ylabel('Temperature (°C)')
    ax7.set_title('Temperature Distribution by Node')
    sp(ax7)
    ax7.grid(axis='y', alpha=0.3)

    # ── PANEL 8: Anomaly method comparison ───────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 0])
    method_counts = {}
    for m, lbl in zip(methods, method_labels):
        if m in anomaly_df.columns:
            method_counts[lbl] = anomaly_df[m].sum()
    if 'is_anomaly' in anomaly_df.columns:
        method_counts['Ground Truth'] = anomaly_df['is_anomaly'].sum()

    bar_colors8 = (colors_m + [DARK['orange']])[:len(method_counts)]
    bars8 = ax8.barh(list(method_counts.keys()),
                      list(method_counts.values()),
                      color=bar_colors8, edgecolor=DARK['bg'],
                      linewidth=0.6, height=0.55)
    for bar, val in zip(bars8, method_counts.values()):
        ax8.text(val + 5, bar.get_y() + bar.get_height()/2,
                  str(int(val)), va='center', fontsize=8.5,
                  color=DARK['text'])
    ax8.set_xlabel('Anomalies detected')
    ax8.set_title('Anomaly Detections per Method')
    sp(ax8)
    ax8.grid(axis='x', alpha=0.3)

    # ── PANEL 9: Temperature forecast ────────────────────────────────────────
    ax9 = fig.add_subplot(gs[3, 1])
    best_model = max(temp_pred, key=lambda m: temp_pred[m]['r2'])
    y_test = temp_pred[best_model]['y_test']
    y_pred = temp_pred[best_model]['y_pred']
    sample_n = min(300, len(y_test))
    idx = np.arange(sample_n)

    ax9.plot(idx, y_test[:sample_n], color=DARK['blue'],
              linewidth=1.2, label='Actual', alpha=0.8)
    ax9.plot(idx, y_pred[:sample_n], color=DARK['red'],
              linewidth=1.2, label='Predicted', alpha=0.8,
              linestyle='--')
    ax9.fill_between(idx,
                      y_test[:sample_n] - 1,
                      y_test[:sample_n] + 1,
                      color=DARK['blue'], alpha=0.1, label='±1°C band')
    r2 = temp_pred[best_model]['r2']
    rmse = temp_pred[best_model]['rmse']
    ax9.text(0.98, 0.05,
              f'Model: {best_model}\nR²={r2:.3f}  RMSE={rmse:.3f}°C',
              transform=ax9.transAxes, ha='right', va='bottom',
              fontsize=8, color=DARK['text'],
              bbox=dict(boxstyle='round,pad=0.4',
                        facecolor=DARK['surface2'],
                        edgecolor=DARK['green'], alpha=0.9))
    ax9.set_xlabel('Test sample index')
    ax9.set_ylabel('Temperature (°C)')
    ax9.set_title('Temperature Forecast — Actual vs Predicted')
    ax9.legend(fontsize=7.5)
    sp(ax9)
    ax9.grid(alpha=0.3)

    # ── PANEL 10: CO2 vs occupancy ────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[3, 2])
    occ     = df[df['motion'] == 1]['co2_ppm'].values
    unocc   = df[df['motion'] == 0]['co2_ppm'].values
    ax10.hist(unocc, bins=30, color=DARK['blue'], alpha=0.6,
               density=True, label='Unoccupied')
    ax10.hist(occ,   bins=30, color=DARK['green'], alpha=0.6,
               density=True, label='Occupied')
    ax10.axvline(np.mean(occ),   color=DARK['teal'],  linewidth=1.5,
                  linestyle='--', label=f'Mean occ={np.mean(occ):.0f}')
    ax10.axvline(np.mean(unocc), color=DARK['purple'], linewidth=1.5,
                  linestyle='--', label=f'Mean unocc={np.mean(unocc):.0f}')
    ax10.set_xlabel('CO₂ (ppm)')
    ax10.set_ylabel('Density')
    ax10.set_title('CO₂ Distribution — Occupied vs Unoccupied')
    ax10.legend(fontsize=7.5, ncol=2)
    sp(ax10)
    ax10.grid(alpha=0.3)

    # ── Footer ────────────────────────────────────────────────────────────────
    fig.text(0.5, 0.008,
              'Sensors: Temperature · Humidity · Air Quality · CO₂ · Motion · Power  ·  '
              'ML: Random Forest · KNN · SVM · Isolation Forest  ·  '
              'IoT Application: Smart Building Analytics',
              ha='center', fontsize=8, color=DARK['muted'])

    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=DARK['bg'])
    print(f"✅ Dashboard saved: {save_path}")
    plt.close(fig)
