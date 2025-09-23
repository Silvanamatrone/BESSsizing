import numpy as np
import pandas as pd

df_dati = pd.read_csv("dataset_full_copia.csv")

df_dati["Time"] = pd.to_datetime(
    df_dati["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

df_PV = df_dati[['Time', 'PV_aggr', 'Prezzo_vendita', 'Incentivo']].copy()
df_carico = df_dati[['Time', 'Carico_energia']].copy()
df_bollette = df_dati[['Time', 'fascia', 'Prezzo F1', 'Prezzo F2', 'Prezzo F3']].copy()

conditions = [
    df_bollette["fascia"] == 1,
    df_bollette["fascia"] == 2,
    df_bollette["fascia"] == 3,
]

choices = [
    df_bollette["Prezzo F1"],
    df_bollette["Prezzo F2"],
    df_bollette["Prezzo F3"],
]


df_bollette["prezzo"] = np.select(conditions, choices, default=np.nan)



df_PV.to_csv("dataset_PV.csv", index=False)
df_carico.to_csv("dataset_carico.csv", index=False)
df_bollette.to_csv("dataset_bollette.csv", index=False)
