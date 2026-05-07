import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from forecast_torch import Forecaster
from microgrid.PV import PVData
from microgrid.demand import DemandData

# Initialize
data = DemandData()

# data = PVData()

start_date = pd.Timestamp('2024-11-11 00:00')  # todo load parameters
n_days = 20

units = 256
layers = 3

model_tested = f"model_20-10-2025_13-05/units{units}_layers{layers}"

forecaster = Forecaster(model_dir=f"models/{model_tested}/",
                        config_path=f"models/{model_tested}/config_used.yaml")
forecaster.load_config()
forecaster.set_data_opt()
forecaster.load_model()

all_days = []

for day_offset in range(n_days):
    day_start = start_date + pd.Timedelta(days=day_offset)
    input_data = data.load(day_start, forecaster.data_opt['n_back'], mode='past')
    forecast = forecaster.predict(input_data)
    forecast_start = input_data.index[-1] + pd.Timedelta(minutes=15)
    timestamps = pd.date_range(start=forecast_start, periods=forecaster.data_opt['n_timesteps'],
                               freq=f"{forecaster.data_opt['freq']}min")
    true_values = data.load(forecast_start, forecaster.data_opt['n_timesteps'], mode='future')
    if len(true_values) != len(timestamps):
        print(f"Mismatch il {day_start.date()}: forecast={len(forecast)}, true={len(true_values)}")

    df_day = pd.DataFrame({
        "timestamp": np.array(timestamps),
        "forecast": np.array(forecast).ravel(),
        "true": np.array(true_values.iloc[:, 0]).ravel()
    })
    all_days.append(df_day)

# Concateno tutti i giorni in un unico DataFrame
df_forecast_all = pd.concat(all_days, ignore_index=True)
df_forecast_all.dropna(subset=['true', 'forecast'], inplace=True)

# Metriche globali
mae_val = np.mean(np.abs(df_forecast_all['true'] - df_forecast_all['forecast']))
rmse_val = np.sqrt(np.mean((df_forecast_all['true'] - df_forecast_all['forecast']) ** 2))
print(f"MAE: {mae_val:.4f}, RMSE: {rmse_val:.4f}")

# Salvataggio CSV
df_forecast_all.to_csv(f"{forecaster.model_dir}/forecast_vs_actual_week.csv", index=False)

# Plot
plt.figure(figsize=(14, 6))
plt.plot(df_forecast_all['timestamp'], df_forecast_all['forecast'], label='Forecast', color='blue', alpha=0.7)
plt.plot(df_forecast_all['timestamp'], df_forecast_all['true'], label='Actual Power', color='black', linewidth=2)
plt.xlabel('Time')
plt.ylabel('Power')
plt.title(f'Forecast vs Actual over {n_days} days')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
