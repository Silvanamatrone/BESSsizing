import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def adf_test(series, title=""):
    """Augmented Dickey-Fuller test."""
    print(f"--- ADF Test: {title} ---")
    result = adfuller(series.dropna(), autolag="AIC")
    output = pd.Series(result[0:4],
                       index=["Test Statistic", "p-value", "# Lags Used", "Number Observations"])
    for key, val in result[4].items():
        output[f"Critical Value ({key})"] = val
    print(output)
    if result[1] <= 0.05:
        print("=> Reject null hypothesis: series is likely stationary")
    else:
        print("=> Fail to reject null: series likely non-stationary")
    print()

def kpss_test(series, title="", regression="c"):
    """KPSS test (null = stationary)."""
    print(f"--- KPSS Test: {title} (regression = {regression}) ---")
    result = kpss(series.dropna(), regression=regression, nlags="auto")
    # result: (statistic, p-value, lags, critical_values)
    stat, p_value, lags, crit = result
    output = pd.Series([stat, p_value, lags],
                       index=["Test Statistic", "p-value", "Lags Used"])
    for key, val in crit.items():
        output[f"Critical Value ({key})"] = val
    print(output)
    if p_value < 0.05:
        print("=> Reject null hypothesis: series is *not* stationary (trend) ")
    else:
        print("=> Fail to reject null: series is stationary (or trend-stationary)")
    print()

def analyze_stationarity(df, col_name, title=None):
    """
    Esegue l'analisi di stazionarietà su una colonna del dataframe.
    Restituisce la serie differenziata se necessario.
    """
    if title is None:
        title = col_name

    series = df[col_name]
    print("== Original series ==")
    adf_test(series, title=title)
    kpss_test(series, title=title, regression="c")
    # anche con trend
    kpss_test(series, title=title, regression="ct")

    # Plot serie originale
    plt.figure(figsize=(12, 4))
    plt.plot(series, label="Original")
    plt.title(f"{title} — Original")
    plt.legend()
    plt.show()

    # Calcola ACF / PACF
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series.dropna(), lags=50, ax=axes[0])
    plot_pacf(series.dropna(), lags=50, ax=axes[1])
    axes[0].set_title("ACF (original)")
    axes[1].set_title("PACF (original)")
    plt.tight_layout()
    plt.show()

    # Se non stazionario, applica differenza (prima differenza)
    series_diff = series.diff().dropna()
    print("== First difference series ==")
    adf_test(series_diff, title=f"{title} (1st diff)")
    kpss_test(series_diff, title=f"{title} (1st diff)", regression="c")
    kpss_test(series_diff, title=f"{title} (1st diff)", regression="ct")

    # Plot differenziata
    plt.figure(figsize=(12, 4))
    plt.plot(series_diff, label="First Difference")
    plt.title(f"{title} — First Difference")
    plt.legend()
    plt.show()

    # ACF / PACF su serie differenziata
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series_diff, lags=50, ax=axes[0])
    plot_pacf(series_diff, lags=50, ax=axes[1])
    axes[0].set_title("ACF (1st diff)")
    axes[1].set_title("PACF (1st diff)")
    plt.tight_layout()
    plt.show()

    return series_diff


if __name__ == "__main__":
    # --- Modifica questo percorso col tuo file / colonna ---
    path = "data/dati_input/dataset_carico_storico.csv"
    df = pd.read_csv(path)
    # Assumi che la colonna temporale si chiami "Time"
    df['Time'] = pd.to_datetime(df['Time'])
    df.set_index('Time', inplace=True)

    # Scegli la colonna da analizzare, es: "PV_aggr"
    col = "Carico_energia"
    series_diff = analyze_stationarity(df, col_name=col, title="PV aggregation")
