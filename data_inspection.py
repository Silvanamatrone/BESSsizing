from os import close
import statsmodels.api as sm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.core.interchange.dataframe_protocol import DataFrame
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.stats import pointbiserialr


df = pd.read_csv('data/dati_input/dataset_carico_storico.csv')

# Converti la colonna tempo in datetime
df['Time'] = pd.to_datetime(df['Time'], format='%Y-%m-%d %H:%M:%S')

# Imposta Time come indice
df.set_index('Time', inplace=True)

# Opzionale: resample orario per avere media ogni ora
df = df.resample('1h').mean()

# Rimuovi eventuali NaN
series = df['Carico_energia'].dropna()


plt.figure(figsize=(10, 4))
plot_acf(series, lags=200)  # puoi cambiare il numero di lag
plt.title("Autocorrelation (ACF) of PV_aggr")
plt.xlabel("Lag")
plt.ylabel("ACF")
plt.show()

plt.figure(figsize=(10, 4))
plot_pacf(series, lags=200, method='ywm')  # 'ywm' evita warning per grandi dataset
plt.title("Partial Autocorrelation (PACF) of PV_aggr")
plt.xlabel("Lag")
plt.ylabel("PACF")
plt.show()

