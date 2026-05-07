import pandas as pd
import matplotlib.pyplot as plt
from forecast_torch import Forecaster
from microgrid.demand import DemandData
from microgrid.microgrid_constr import GridComponent
from microgrid.PV import PVData

pv_plant = GridComponent(PVData(), Forecaster(model_dir=f"models/model_17-10-2025_11-10/units32_layers1/",
                                              config_path=f"models/model_17-10-2025_11-10/units32_layers1/config_used.yaml"))

actual = pv_plant.get_power('2024-01-11 00:00')
predictions = pv_plant.get_predictions('2024-01-11 00:00')

# data = DemandData()

data = PVData()

model_tested = "model_17-10-2025_11-10/units32_layers1/"  # todo: load from config

forecaster = Forecaster(model_dir=f"models/{model_tested}/", config_path=f"models/{model_tested}/config_used.yaml")
forecaster.load_config()
forecaster.set_data_opt()
forecaster.load_model()

input_data = data.load('2024-01-11 00:00', forecaster.data_opt['n_back'], mode='past')

forecast = forecaster.predict(input_data)

forecast_start = input_data.index[-1] + pd.Timedelta(minutes=15)

true_values = data.load(forecast_start, forecaster.data_opt['n_timesteps'], mode='future')

timestamps = pd.date_range(start=forecast_start, periods=forecaster.data_opt['n_timesteps'],
                           freq=f"{forecaster.data_opt['freq']}min")
df_forecast = pd.DataFrame({
    "timestamp": timestamps,
    "forecast": forecast.squeeze(),
    "true": true_values.iloc[:, 0].values
})

df_forecast.to_csv(f"{forecaster.model_dir}/forecast_vs_actual.csv", index=False)

# Plot
plt.figure(figsize=(12, 6))
plt.plot(timestamps, forecast, label='Forecast', color='blue')
plt.plot(timestamps, true_values, label='Actual Power', color='black', linewidth=2)
plt.xlabel('Time')
plt.ylabel('Power')
plt.title('Forecast vs Actual')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
