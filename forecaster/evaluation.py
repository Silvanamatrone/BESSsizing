import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from forecaster.forecast_torch import Forecaster
from microgrid.demand import DemandData

### Metric functions



### Load model and data
n_days = 130
start_day = 630
quantiles = [0.2, 0.5, 0.8]
model_dir = "forecaster/models/model_30-06-2025_12-34"
config_path = f"{model_dir}/config_used.yaml"

data = DemandData()
forecaster = Forecaster(model_dir=model_dir, config_path=config_path)
forecaster.load_config()
forecaster.set_data_opt()
forecaster.load_model()

df = data.data.copy()
df['times'] = pd.to_datetime(df['times'])
df.set_index('times', inplace=True)
df.index = df.index.floor('15T')

all_forecasts = []

# Metrics lists
pinball_vals = []
crps_vals = []
picp_vals = []
wis_vals = []
true_power_vals = []

for day_offset in range(n_days):
    start_idx = (start_day + day_offset) * 96
    window_size = forecaster.data_opt['n_back'] + 672
    input_data = df.iloc[start_idx: start_idx + window_size].copy()

    results = forecaster.predict(input_data)
    q20 = results.get(quantiles[0]).flatten()
    q50 = results.get(quantiles[1]).flatten()
    q80 = results.get(quantiles[2]).flatten()

    forecast_start = input_data.index[-1] + pd.Timedelta(minutes=15)
    timestamps = pd.date_range(start=forecast_start, periods=len(q50), freq='15min')
    true_values = df.reindex(timestamps)['power'].values

    df_day = pd.DataFrame({
        'timestamp': timestamps,
        'true_power': true_values,
        'q20_forecast': q20,
        'q50_forecast': q50,
        'q80_forecast': q80,
    })
    all_forecasts.append(df_day)

    # Metrics per forecast point
    for i in range(len(q50)):
        y_true = true_values[i]
        if np.isnan(y_true):
            continue
        qdict = {0.2: q20[i], 0.5: q50[i], 0.8: q80[i]}
        pinball_vals.append(pinball_loss(y_true, q50[i], 0.5))
        crps_vals.append(crps_approx(y_true, qdict, quantiles))
        wis_vals.append(wis(y_true, qdict, quantiles))
        picp_vals.append((y_true >= q20[i]) and (y_true <= q80[i]))
        true_power_vals.append(y_true)

# Combine forecast data
df_forecast_all = pd.concat(all_forecasts, axis=0)
csv_path = f"{forecaster.model_dir}/forecast_vs_actual_all_days.csv"
df_forecast_all.to_csv(csv_path, index=False)
print(f"Saved forecast vs actual to: {csv_path}")

### Plotting
plt.figure(figsize=(14, 6))
plt.plot(df_forecast_all['timestamp'], df_forecast_all['q50_forecast'], label='Q50 Forecast', color='blue')
plt.fill_between(df_forecast_all['timestamp'],
                 df_forecast_all['q20_forecast'],
                 df_forecast_all['q80_forecast'],
                 color='blue', alpha=0.2, label='Q20–Q80 Range')

mask = ~np.isnan(df_forecast_all['true_power'])
plt.plot(df_forecast_all['timestamp'][mask], df_forecast_all['true_power'][mask],
         label='Actual Power', color='black', linewidth=2)

plt.xlabel('Time')
plt.ylabel('Power')
plt.title(f'Forecast vs Actual over {n_days} Day(s)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

### Evaluation Results
mean_pinball = np.mean(pinball_vals)
mean_crps = np.mean(crps_vals)
mean_wis = np.mean(wis_vals)
mean_picp = np.mean(picp_vals)
mean_power = np.mean(true_power_vals)
normalized_wis = mean_wis / mean_power

print(f"\n Evaluation Metrics over {len(pinball_vals)} forecast points:")
print(f"• Pinball Loss (Q=0.5): {mean_pinball:.4f}")
print(f"• CRPS (approx): {mean_crps:.4f}")
print(f"• WIS: {mean_wis:.4f}")
print(f"• Normalized WIS: {normalized_wis:.4f} ({normalized_wis * 100:.2f}%)")
print(f"• PICP (80% Interval): {mean_picp * 100:.2f}%")
