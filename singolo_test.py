import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import configparser
import numpy_financial as npf

# --- Importa dati ---

dati_carico = pd.read_csv("data/dati_input/dataset_carico.csv")
dati_carico["Time"] = pd.to_datetime(
    dati_carico["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )
print(max(dati_carico['Carico_energia']))

dati_PV = pd.read_csv("data/dati_input/dataset_PV.csv")
dati_PV["Time"] = pd.to_datetime(
    dati_PV["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

dati_bollette = pd.read_csv("data/dati_input/dataset_prezzi.csv")
dati_bollette["Time"] = pd.to_datetime(
    dati_bollette["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

picco_coperto_percentuale = 80  # ad esempio 80%
n_BESS = 5  # numero moduli batteria
pv_modules = 3


def get_list(config, section, option, type_func=float):
    raw_value = config.get(section, option)
    return [type_func(x.strip()) for x in raw_value.split(",")]


# --- Importa config.ini e i relativi parametri ---
config = configparser.ConfigParser()
config.read("config.ini")

batt_param = {
    "Potenza_nominale_sing": config.getfloat("battery", "Potenza_nominale_sing"),
    "Capacita_accumulo_nom_sing": config.getfloat("battery", "Capacita_accumulo_nom_sing"),
    "DoD": config.getfloat("battery", "DoD"),
    "eta_charge": config.getfloat("battery", "eta_charge"),
    "eta_discharge": config.getfloat("battery", "eta_discharge"),
    "costo_unitario_kWh": config.getint("battery", "costo_unitario_kWh"),
    "perc_manutenzione": config.getfloat("battery", "perc_manutenzione"),
    "SOC_init": config.getfloat("battery", "SOC_init"),
    "N_cicli_EoL": config.getfloat("battery", "N_cicli_EoL"),
    "C_EoL": config.getfloat("battery", "Capacita_residua_EoL"),
}

pv_param = {
    "pv_modulare": config.getboolean("pv", "pv_modulare"),
    "pv_size_campo": config.getfloat("pv", "pv_size_campo", fallback=0.0),
    "pv_size_ref": config.getfloat("pv", "pv_size_ref"),
    "costo_unitario_kW": config.getfloat("pv", "costo_unitario_kW"),
    "perc_manutenzione": config.getfloat("pv", "perc_manutenzione")
}

sim_param = {
    "delta_t": config.getfloat("sim", "delta_t"),
    "soglia_soc": config.getfloat("sim", "soglia_soc"),
    "numero_fasce_max": config.getfloat("sim", "numero_fasce_max"),
    "numero_fasce_min": config.getfloat("sim", "numero_fasce_min"),
    "picco_carico": config.getfloat("sim", "picco_carico"),
    "picco_carico_ref": config.getfloat("sim", "picco_carico_ref"),
    "orizzonte_anni": config.getint("sim", "orizzonte_anni"),
}

# Riscala dati di carico sul picco massimo desiderato
sim_param['carico_perc'] = sim_param['picco_carico'] / sim_param['picco_carico_ref']

dati_carico['Carico_energia'] = dati_carico['Carico_energia'] * sim_param['carico_perc']

# Crea DataFrame unico di tutti i dati
df_dati = (
    dati_carico
    .merge(dati_PV, on="Time", how="outer")
    .merge(dati_bollette, on="Time", how="outer")
    .sort_values("Time")
    .reset_index(drop=True)
)

risultati = []

# --- Parametri singolo scenario ---
picco_coperto_percentuale = 40
n_BESS = 5
pv_modules = 10

df = df_dati.copy()

# Riscala i dati PV
if pv_param['pv_modulare']:
    pv_param['pv_size'] = pv_param['pv_size_campo'] * pv_modules
    pv_param['pv_perc'] = pv_param['pv_size'] / pv_param['pv_size_ref']
    df['PV_aggr'] = df['PV_aggr'] * pv_param['pv_perc']
else:
    pv_param['pv_size'] = pv_param['pv_size_ref']

soglia_percentuale = (100 - picco_coperto_percentuale) / 100

# Calcola caratteristiche batteria
P_batt_max = batt_param["Potenza_nominale_sing"] * n_BESS
E_batt_max = P_batt_max * sim_param['delta_t']
E_nom_kWh = batt_param["Capacita_accumulo_nom_sing"] * n_BESS
E_usable = E_nom_kWh * batt_param['DoD']
SOC_start = batt_param['SOC_init'] / 100 * E_usable

SOC_series = []
soc = SOC_start
E_carica_PV_list = []
E_carica_rete_list = []
E_scarica_list = []
Immissione_list = []
Prelievo_list = []

risparmio_spostamento_series = []
risparmio_carica_PV_series = []
risparmio_PV_usato_series = []

df['Data'] = df['Time'].dt.date
df['Mese'] = df['Time'].dt.to_period('M')

# Valore soglia oltre il quale il carico deve essere coperto dalla batteria
df['Picco_giornaliero'] = df.groupby('Data')['Carico_energia'].transform('max')
df['Soglia_picco'] = df['Picco_giornaliero'] * soglia_percentuale

# Ranking giornaliero dei prezzi
df['prezzo_max_giornaliero'] = df.groupby('Data')['prezzo'].transform('max')
df['prezzo_min_giornaliero'] = df.groupby('Data')['prezzo'].transform('min')
df["rank_giornaliero"] = df.groupby("Data")["prezzo"].rank(method="dense", ascending=False)
df["rank_max_giornaliero"] = df.groupby("Data")["rank_giornaliero"].transform("max")

# Soglia SOC minima
target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable

# --- Ciclo principale sul DataFrame ---
for i, row in df.iterrows():
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0

    # inizializza sempre i risparmi
    risparmio_spostata = 0.0
    risparmio_carica_PV = 0.0
    risparmio_PV_usato = 0.0

    # Autoconsumo
    carico_netto = max(row['Carico_energia'] - row['PV_aggr'], 0)
    excess_PV = max(row['PV_aggr'] - row['Carico_energia'], 0)
    PV_usato = min(row['Carico_energia'], row['PV_aggr'])
    risparmio_PV_usato = PV_usato * row['prezzo']

    # Giorni festivi con una sola fascia
    if row['prezzo_max_giornaliero'] == row['prezzo_min_giornaliero']:
        df.at[i, 'rank_giornaliero'] = 100

    # Scarica batteria in fascia costosa
    if row['rank_giornaliero'] <= sim_param['numero_fasce_max'] and carico_netto >= row['Soglia_picco']:
        E_scarica = min(carico_netto - row['Soglia_picco'], soc, E_batt_max)
        soc -= E_scarica

    elif excess_PV > 0:
        # Carica batteria da PV
        spazio = E_usable - soc
        if spazio > 0:
            E_carica_PV = min(excess_PV, spazio, row['Soglia_picco'])
            soc += E_carica_PV * batt_param['eta_charge']
            excess_PV -= E_carica_PV
            risparmio_carica_PV = E_carica_PV * row['prezzo_min_giornaliero']
        # Immissione in rete
        if excess_PV > 0:
            Immissione = excess_PV
    else:
        # Carica batteria da rete in fascia economica
        if row['rank_giornaliero'] >= row['rank_max_giornaliero'] - (sim_param['numero_fasce_min'] - 1) \
                and soc < target_SOC_min and excess_PV == 0 and row['Carico_energia'] < row['Soglia_picco']:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
            soc += E_carica_rete * batt_param['eta_charge']

    # Energia prelevata
    Prelievo = max(0, row['Carico_energia'] - row['PV_aggr'] - E_scarica) + E_carica_rete
    risparmio_spostata = (E_scarica - E_carica_rete) * row['prezzo']

    # Salvataggio valori
    SOC_series.append(soc)
    E_carica_PV_list.append(E_carica_PV)
    E_carica_rete_list.append(E_carica_rete)
    E_scarica_list.append(E_scarica)
    Immissione_list.append(Immissione)
    Prelievo_list.append(Prelievo)
    risparmio_spostamento_series.append(risparmio_spostata)
    risparmio_carica_PV_series.append(risparmio_carica_PV)
    risparmio_PV_usato_series.append(risparmio_PV_usato)

# --- Aggiungi colonne al DataFrame ---
df['SOC'] = SOC_series
df['E_carica_PV'] = E_carica_PV_list
df['E_carica_rete'] = E_carica_rete_list
df['E_scarica'] = E_scarica_list
df['Immissione'] = Immissione_list
df['Prelievo_rete'] = Prelievo_list
df['E_carica'] = df['E_carica_PV'] + df['E_carica_rete']

# --- Calcolo costi e risparmi ---
df['Costo_baseline'] = df['Carico_energia'] * df['prezzo']
df['Costo_prelievo'] = df['Prelievo_rete'] * df['prezzo']
df['Ricavi_Immissione'] = df['Immissione'] * df['Prezzo_vendita']
df['Costo_finale'] = df['Costo_prelievo'] - df['Ricavi_Immissione']

costo_baseline = df['Costo_baseline'].sum()
costo_finale = df['Costo_finale'].sum()
risparmio = costo_baseline - costo_finale

risparmio_shift = sum(risparmio_spostamento_series)
risparmio_carica_PV = sum(risparmio_carica_PV_series)
risparmio_PV_usato = sum(risparmio_PV_usato_series)

# --- CAPEX e OPEX ---
CAPEX_PV = pv_param['pv_size'] * pv_param['costo_unitario_kW']
CAPEX_batt = E_nom_kWh * batt_param['costo_unitario_kWh']
CAPEX_totale = CAPEX_PV + CAPEX_batt

OPEX_PV = CAPEX_PV * pv_param['perc_manutenzione']
OPEX_batt = CAPEX_batt * batt_param['perc_manutenzione']
OPEX_totale = OPEX_PV + OPEX_batt

# --- Aging batteria e risparmio annuo degradato ---
orizzonte_anni = sim_param['orizzonte_anni']
degrad_per_cycle = (1.0 - batt_param['C_EoL']) / batt_param['N_cicli_EoL']

C_res_list = []
risparmio_annuo_list = []

for anno in range(1, orizzonte_anni + 1):
    df_anno = df.copy()
    df_anno['SOC_norm'] = df_anno['SOC'] / E_nom_kWh
    soc_series = df_anno['SOC_norm'].to_numpy()
    deltas = np.abs(np.diff(soc_series))
    EFC_annual = np.sum(deltas) / 2.0
    EFC_cum = EFC_annual * anno
    C_res_annual = max(batt_param['C_EoL'], 1.0 - EFC_cum * degrad_per_cycle)
    C_res_list.append(C_res_annual)
    risparmio_annuo_list.append(risparmio * C_res_annual)

C_res_finale = C_res_list[-1]

# --- Flussi di cassa e IRR ---
flussi_cassa = [-CAPEX_totale] + [r - OPEX_totale for r in risparmio_annuo_list]
IRR_percent = npf.irr(flussi_cassa) * 100

# --- Payback ---
cumulato = 0
payback = None
for i, r in enumerate(risparmio_annuo_list):
    if i == 0:
        cumulato += (r - OPEX_totale - CAPEX_totale)
    else:
        cumulato += (r - OPEX_totale)
    if payback is None and cumulato >= 0:
        payback = i + 1

# --- ROI annuo medio ---
ROI_percent = np.mean([(r - OPEX_totale) / CAPEX_totale * 100 for r in risparmio_annuo_list])

# --- LCOS ---
discount_rate = 0.07
costi_attualizzati = 0
energia_attualizzata = 0
for anno in range(1, orizzonte_anni + 1):
    E_scaricata_annua = df['E_scarica'].sum()
    if anno == 1:
        costi_attualizzati += (CAPEX_batt + OPEX_batt) / (1 + discount_rate) ** anno
    else:
        costi_attualizzati += OPEX_batt / (1 + discount_rate) ** anno
    energia_attualizzata += E_scaricata_annua / (1 + discount_rate) ** anno

LCOS = costi_attualizzati / energia_attualizzata if energia_attualizzata > 0 else None

# --- Stampa risultati ---
print(f"IRR: {IRR_percent:.2f}%")
print(f"Payback: {payback} anni")
print(f"ROI annuo medio: {ROI_percent:.2f}%")
print(f"LCOS: {LCOS:.2f}")

# --- Salva risultati in DataFrame ---
risultati = [{
    "Numero campi PV": pv_modules,
    "Picco coperto [%]": picco_coperto_percentuale,
    "Numero moduli batterie": n_BESS,
    "Capacità batteria [kWh]": E_nom_kWh,
    "Costo Annuale baseline [€]": round(costo_baseline, 2),
    "Risparmio annuo [€]": round(risparmio, 2),
    "Risparmio shift [€]": round(risparmio_shift, 2),
    "Risparmio carica PV [€]": round(risparmio_carica_PV, 2),
    "Risparmio PV autoconsumo [€]": round(risparmio_PV_usato, 2),
    "Ricavi PV immissione[€]": round(df['Ricavi_Immissione'].sum(), 2),
    "CAPEX [€]": round(CAPEX_totale, 2),
    "CAPEX batteria [€]": round(CAPEX_batt, 2),
    "CAPEX PV [€]": round(CAPEX_PV, 2),
    "OPEX [€]": round(OPEX_totale, 2),
    "OPEX batteria [€]": round(OPEX_batt, 2),
    "OPEX PV [€]": round(OPEX_PV, 2),
    "ROI annuo medio [%]": round(ROI_percent, 2),
    "IRR [%]": round(IRR_percent, 2),
    "Payback period [anni]": payback,
    "Capacità residua finale": round(C_res_finale, 2),
    "Levelized_cost_of_storage": round(LCOS, 2)
}]

df_risultati = pd.DataFrame(risultati)
df_risultati.to_csv("risultati_test_singolo.csv", index=False)
df.to_csv("simulazione_singola.csv")
