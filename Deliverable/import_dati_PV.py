import requests
import pandas as pd
import matplotlib.pyplot as plt

def importa_dati_pv(lat, lon, kwp, tilt=10, azimuth=160, losses=0.14, start_year=None, end_year=None):
    """
    Simula produzione PV usando PVGIS API con calcolo diretto della produzione.

    lat, lon: coordinate geografiche
    kwp: potenza di picco installata (kW)
    tilt: inclinazione moduli (gradi)
    azimuth: orientamento moduli (0 = nord, 180 = sud)
    losses: perdite totali stimate (es. 0.14 = 14%)
    start_year, end_year: intervallo anni (facoltativo)
    """
    endpoint = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"
    params = {
        "lat": lat,
        "lon": lon,
        "peakpower": kwp,
        "loss": losses * 100,
        "angle": tilt,
        "aspect": azimuth,
        "dataset": "PVGIS-ERA5",
        "timeinterval": "hourly",
        "pvcalculation": 1,
        "outputformat": "json"
    }
    if start_year:
        params["startyear"] = start_year
    if end_year:
        params["endyear"] = end_year

    resp = requests.get(endpoint, params=params)
    resp.raise_for_status()
    data = resp.json()

    hourly = data["outputs"]["hourly"]
    df = pd.DataFrame(hourly)

    # Parsing tempo
    df["time"] = pd.to_datetime(df["time"], format="%Y%m%d:%H%M", utc=True)
    df.set_index("time", inplace=True)

    # Colonna produzione in kWh
    if "P" in df.columns:
        df["produzione_kWh"] = df["P"] / 1000  # W → kWh
    else:
        df["produzione_kWh"] = df["G(i)"] / 1000 * kwp * (1 - losses)

    df["Time"] = df.index.tz_localize(None)  # rimuove il +00:00
    df.rename(columns={"produzione_kWh": "PV_aggr"}, inplace=True)

    # Produzione annua
    produzione_annua = df["PV_aggr"].sum()

    df = df[['Time', 'PV_aggr']]
    df = df[~((df["Time"].dt.month == 2) & (df["Time"].dt.day == 29))]
    df["Time"] = df["Time"].apply(lambda d: d.replace(year=2023))

    df["Anno"] = df["Time"].dt.year
    df["Mese"] = df["Time"].dt.month

    # carica prezzi di vendita mensili
    prezzi_mensili = pd.DataFrame({
        "Anno": [2022] * 12 + [2023] * 12 + [2024] * 12 + [2025] * 5,
        "Mese": list(range(1, 13)) * 3 + list(range(1, 6)),
        "Prezzo_vendita": [
            0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058,
            0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.058, 0.092, 0.097, 0.145, 0.514, 0.967,
            0.074, 0.067, 0.059, 0.058, 0.064, 0.080, 0.102, 0.116, 0.087, 0.094, 0.106, 0.114,
            0.129, 0.129, 0.090, 0.053, 0.053
        ],
        "Incentivo": [0.388] * 41
    })
    df_merge = pd.merge(df, prezzi_mensili, on=["Anno", "Mese"], how="left")
    df_merge['Time'] = pd.to_datetime(df_merge['Time'])

    df_merge['Time'] = df_merge['Time'].dt.floor('H')
    df_fin = df_merge.set_index('Time').resample('15T').interpolate(method='linear').reset_index()

    return df_fin, produzione_annua


if __name__ == "__main__":
    lat = 45.5416
    lon = 10.2118
    kwp = 353.77

    df_out, annua = importa_dati_pv(
        lat, lon, kwp,
        tilt=10, azimuth=160, losses=0.14,
        start_year=2020,
        end_year=2020
    )

    df_out.to_csv('dataset_PV.csv')

    plt.figure(figsize=(15, 6))
    plt.plot(df_out["Time"], df_out["PV_aggr"], linewidth=0.7)
    plt.title("Produzione FV - Serie temporale (2023)")
    plt.xlabel("Tempo")
    plt.ylabel("Produzione (kWh)")
    plt.grid(True)
    plt.show()
