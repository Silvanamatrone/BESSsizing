import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from vecchio.parameters import PV_param, batt_param

# carica dati pv e datetime (Produzione Fotovoltaica da Synaptic)(kWh)
df_pv = pd.read_csv('../combined_data.csv')
df_pv["Time"] = pd.to_datetime(
    df_pv["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )
df_pv = df_pv.fillna(0)

df_pv["PV_1"] = df_pv["SolarLab2 Sezione1 - Energy"]
df_pv["PV_1"] = df_pv["PV_1"].clip(upper=PV_param['Sezione_1']['Potenza_nominale_connessione'] * 0.25)
df_pv["PV_2"] = df_pv["SolarLab2 Sezione2 - Energy"]
df_pv["PV_2"] = df_pv["PV_2"].clip(upper=PV_param['Sezione_2']['Potenza_nominale_connessione'] * 0.25)
df_pv["PV_3"] = df_pv["SolarLab2 Sezione3 - Energy"]
df_pv["PV_3"] = df_pv["PV_3"].clip(upper=PV_param['Sezione_3']['Potenza_nominale_connessione'] * 0.25)
df_pv["PV_4"] = df_pv["SolarLab2 Sezione4 - Energy"]
df_pv["PV_4"] = df_pv["PV_4"].clip(upper=PV_param['Sezione_4']['Potenza_nominale_connessione'] * 0.25)
df_pv["PV_aggr"] = df_pv["PV_1"] + df_pv["PV_1"] + df_pv["PV_2"] + df_pv["PV_3"] + df_pv["PV_4"]
df_pv['Irr'] = df_pv['SolarLab2 Sezione1 - Irradiation Horizontal']
df_pv.to_csv('dataset_PV.csv')

plt.figure(figsize=(12, 6))
plt.plot(df_pv['Time'], df_pv['PV_aggr'], label='Prelievo', color='blue')
#plt.plot(df_pv['Time'], df_pv['Irr'], label='Immissione', color='orange')
plt.xlabel('Time')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print('oooo')
