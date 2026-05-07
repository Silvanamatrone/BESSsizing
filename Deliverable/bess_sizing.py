import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import configparser
import numpy_financial as npf
import os

caso_studio = 'brescia'


def gestione_batteria_scenario_1(row, soc, E_usable, E_batt_max, batt_param, sim_param):
    """
    Logica ibrida basata sul rank giornaliero:
    - Scarica in fasce costose (rank basso) se carico > soglia e SOC > 0
    - Carica sempre da PV se disponibile (come nella logica modificata)
    - Immissione in rete dell’eccesso PV se la batteria è piena
    - Carica da rete solo in fasce economiche (rank alto) e se SOC < soglia minima
    """

    # --- Inizializzazione ---
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0
    PV_usato = 0.0

    # --- Autoconsumo e surplus PV ---
    carico = row['Carico_energia']
    PV_aggr = row['PV_aggr']
    carico_netto = max(carico - PV_aggr, 0)
    excess_PV = max(PV_aggr - carico, 0)
    PV_usato = min(carico, PV_aggr)

    # --- Giornate con un solo prezzo (rank irrilevante) ---
    if row['prezzo_max_giornaliero'] == row['prezzo_min_giornaliero']:
        rank_giornaliero = 100
    else:
        rank_giornaliero = row['rank_giornaliero']

    # --- Scarica batteria in fasce costose (rank basso) ---
    if rank_giornaliero <= sim_param['numero_fasce_max'] and carico_netto >= row['Soglia_picco'] and soc > 0:
        E_scarica = min(carico_netto - row['Soglia_picco'], soc, E_batt_max)
        soc -= E_scarica / batt_param['eta_discharge']

    # --- Carica batteria da PV
    if excess_PV > 0 and E_scarica == 0:
        spazio = E_usable - soc
        if spazio > 0:
            E_carica_PV = min(excess_PV, spazio, E_batt_max)
            soc += E_carica_PV * batt_param['eta_charge']
            excess_PV -= E_carica_PV
        # Se resta PV in eccesso → immissione in rete
        if excess_PV > 0:
            Immissione = excess_PV

    # --- Carica batteria da rete in fasce economiche (rank alto) ---
    else:
        # Carica batteria da rete in fascia economica
        target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable
        if rank_giornaliero >= row['rank_max_giornaliero'] - (sim_param['numero_fasce_min'] - 1) \
                and soc < target_SOC_min and row['Carico_energia'] < row['Soglia_picco'] and \
                row['spread_giornaliero'] >= sim_param['min_spread']:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
            soc += E_carica_rete * batt_param['eta_charge']

    # --- Energia prelevata a valle ---
    Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete

    return E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc


def gestione_batteria_scenario_2(row, soc, E_usable, E_batt_max, batt_param, sim_param):
    """
    Logica 2: gestione batteria con scarica per picco, carica PV e gestione immissione in rete più dettagliata
    """
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0
    PV_usato = 0.0
    carico_netto = row['Carico_energia']

    # Giornate con un solo prezzo
    if row['prezzo_max_giornaliero'] == row['prezzo_min_giornaliero']:
        rank_giornaliero = 100
    else:
        rank_giornaliero = row['rank_giornaliero']

    # Scarica batteria in fascia costosa e immissione PV
    if rank_giornaliero <= sim_param['numero_fasce_max'] and carico_netto >= row['Soglia_picco'] and soc > 0:
        E_scarica = min(carico_netto - row['Soglia_picco'], soc, E_batt_max)
        soc -= E_scarica / batt_param['eta_discharge']
        if row['PV_aggr'] > 0:
            Immissione = row['PV_aggr']

    if row['PV_aggr'] > 0 and E_scarica == 0:
        # Carica batteria da PV
        spazio = E_usable - soc
        if spazio > 0:
            E_carica_PV = min(row['PV_aggr'], spazio, E_batt_max)
            soc += E_carica_PV * batt_param['eta_charge']
            excess_PV = row['PV_aggr'] - E_carica_PV

            # Autoconsumo
            if excess_PV > 0:
                carico_netto = max(row['Carico_energia'] - excess_PV, 0)
                PV_usato = min(excess_PV, row['Carico_energia'])
                excess_PV = max(excess_PV - PV_usato, 0)

            # Immissione in rete
            if excess_PV > 0:
                Immissione = excess_PV

        else:
            PV_usato = min(row['PV_aggr'], row['Carico_energia'])
            carico_netto = max(row['Carico_energia'] - PV_usato, 0)
            Immissione = max(row['PV_aggr'] - PV_usato, 0)


    else:

        # Carica batteria da rete in fascia economica

        target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable
        if rank_giornaliero >= row['rank_max_giornaliero'] - (sim_param['numero_fasce_min'] - 1)\
                and soc < target_SOC_min and row['Carico_energia'] < row['Soglia_picco'] and row['spread_giornaliero'] < sim_param['min_spread']:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
            soc += E_carica_rete * batt_param['eta_charge']

    # Energia prelevata a valle
    Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete

    return E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc


def get_list(config, section, option, type_func=float):
    raw_value = config.get(section, option)
    return [type_func(x.strip()) for x in raw_value.split(",")]


# --- Importa config.ini e i relativi parametri ---
config = configparser.ConfigParser()
config.read(f"config_{caso_studio}.ini")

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
    "N_anni_EoL_calendar": config.getfloat("battery", "N_anni_EoL_calendar")
}

pv_param = {
    "pv_modulare": config.getboolean("pv", "pv_modulare"),
    "n_pv_modules_list": get_list(config, "pv", "pv_modules_list", int),
    "pv_size_campo": config.getfloat("pv", "pv_size_campo", fallback=0.0),
    "pv_size_ref": config.getfloat("pv", "pv_size_ref"),
    "costo_unitario_kW": config.getfloat("pv", "costo_unitario_kW"),
    "costo_unitario_manutenzione_kW": config.getfloat("pv", "costo_unitario_manutenzione_kW"),
    "perc_manutenzione": config.getfloat("pv", "perc_manutenzione"),
    "P_EoL_PV": config.getfloat("pv", "P_EoL_PV")
}

sim_param = {
    "scenario": config.getint("sim", "scenario"),
    "delta_t": config.getfloat("sim", "delta_t"),
    "n_BESS_list": get_list(config, "sim", "n_BESS_list", int),
    "picco_coperto_percentuali": get_list(config, "sim", "picco_coperto_percentuali", float),
    "soglia_soc": config.getfloat("sim", "soglia_soc"),
    "numero_fasce_max": config.getfloat("sim", "numero_fasce_max"),
    "numero_fasce_min": config.getfloat("sim", "numero_fasce_min"),
    "riscala_carico": config.getboolean("sim", "riscala_carico"),
    "picco_carico": config.getfloat("sim", "picco_carico"),
    "picco_carico_ref": config.getfloat("sim", "picco_carico_ref"),
    "orizzonte_anni": config.getint("sim", "orizzonte_anni"),
    "discount_rate": config.getfloat("sim", "discount_rate"),
    "min_spread": config.getfloat("sim", "min_spread"),
    "reinves_batteria": config.getboolean("sim", "reinves_batteria"),
}

# --- Importa dati ---
dati_carico = pd.read_csv(f"dati/dati_input/{caso_studio}/dataset_carico.csv")
dati_carico["Time"] = pd.to_datetime(
    dati_carico["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )
print(max(dati_carico['Carico_energia']))
tempo_max = dati_carico.loc[dati_carico['Carico_energia'].idxmax(), 'Time']
print("Il massimo si verifica a tempo =", tempo_max)

dati_PV = pd.read_csv(f"dati/dati_input/{caso_studio}/dataset_PV.csv")
dati_PV["Time"] = pd.to_datetime(
    dati_PV["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

dati_bollette = pd.read_csv(f"dati/dati_input/{caso_studio}/dataset_prezzi.csv")
dati_bollette["Time"] = pd.to_datetime(
    dati_bollette["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

funzioni_batteria = {
    1: gestione_batteria_scenario_1,
    2: gestione_batteria_scenario_2
}

# Selezione dinamica
logica_scelta = funzioni_batteria[sim_param['scenario']]

if sim_param['riscala_carico']:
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

for picco_coperto_percentuale in sim_param['picco_coperto_percentuali']:
    for n_BESS in sim_param['n_BESS_list']:

        for pv_modules in pv_param['n_pv_modules_list']:
            df = df_dati.copy()

            # Riscala i dati PV
            if pv_param['pv_modulare']:
                pv_param['pv_size'] = pv_param['pv_size_campo'] * pv_modules
                pv_param['pv_perc'] = pv_param['pv_size'] / pv_param['pv_size_ref']

                df['PV_aggr'] = df['PV_aggr'] * pv_param['pv_perc']
            else:
                pv_param['pv_size'] = pv_param['pv_size_ref']

            soglia_percentuale = (100 - picco_coperto_percentuale) / 100

            # Calcola le caratteristiche della batteria in base al numero di moduli da simulare
            P_batt_max = batt_param["Potenza_nominale_sing"] * n_BESS
            E_batt_max = P_batt_max * sim_param['delta_t']
            E_nom_kWh = batt_param["Capacita_accumulo_nom_sing"] * n_BESS
            E_usable = E_nom_kWh * batt_param['DoD']
            SOC_start = batt_param['SOC_init'] / 100 * E_usable
            soc = SOC_start

            SOC_list = []
            Autoconsumo_list = []
            E_scarica_list = []
            E_carica_PV_list = []
            E_carica_rete_list = []
            Immissione_list = []
            Prelievo_list = []

            df['Data'] = df['Time'].dt.date
            df['Mese'] = df['Time'].dt.to_period('M')

            # Valore di soglia oltre il quale il carico deve essere coperto dalla batteria
            df['Picco_giornaliero'] = df.groupby('Data')['Carico_energia'].transform('max')
            df['Soglia_picco'] = df['Picco_giornaliero'] * soglia_percentuale

            # Ranking giornaliero dei prezzi e individua le relative fasce costose ed economiche
            df['prezzo_max_giornaliero'] = df.groupby('Data')['prezzo'].transform('max')
            df['prezzo_min_giornaliero'] = df.groupby('Data')['prezzo'].transform('min')
            df['spread_giornaliero'] = df['prezzo_max_giornaliero'] - df['prezzo_min_giornaliero']
            df["rank_giornaliero"] = df.groupby("Data")["prezzo"].rank(method="dense", ascending=False)
            df["rank_max_giornaliero"] = df.groupby("Data")["rank_giornaliero"].transform("max")
            df['Soglia_picco'] = df['Picco_giornaliero'] * soglia_percentuale

            # Soglia SOC per carica nella fascia minima
            target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable

            for i, row in df.iterrows():
                E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc = logica_scelta(
                    row, soc, E_usable, E_batt_max, batt_param, sim_param
                )

                # Aggiorna DataFrame
                df.at[i, 'E_carica_PV'] = E_carica_PV
                df.at[i, 'E_carica_rete'] = E_carica_rete
                df.at[i, 'E_scarica'] = E_scarica
                df.at[i, 'Immissione'] = Immissione
                df.at[i, 'Autoconsumo'] = PV_usato
                df.at[i, 'Prelievo_rete'] = Prelievo
                df.at[i, 'SOC'] = soc

            # --- Calcolo costi e risparmi ---
            df['Costo_baseline'] = df['Carico_energia'] * df['prezzo']  # Costo dell'energia senza PV e batteria
            df['Costo_prelievo'] = df['Prelievo_rete'] * df['prezzo']  # Costo con PV + batteria
            df['risparmio_autoconsumo'] = df['Autoconsumo'] * df['prezzo']  # Risparmio da autoconsumo FV
            df['risparmio_carica_PV'] = df['E_carica_PV'] * df['prezzo_min_giornaliero']  # Risparmio da carica FV
            df['costo_carica_rete'] = df['E_carica_rete'] * df['prezzo_min_giornaliero']

            # Risparmio da energia spostata (peak shaving / arbitraggio)
            df['risparmio_spostata'] = df['E_carica_rete'] * (df['prezzo_max_giornaliero'] - df['prezzo'])

            # Risparmio totale
            df['risparmio_totale'] = (
                    df['risparmio_autoconsumo'] +
                    df['risparmio_carica_PV'] +
                    df['risparmio_spostata']
            )

            # Ricavi da immissione in rete
            df['Ricavi_Immissione'] = df['Immissione'] * df['Prezzo_vendita']

            # Costo finale e risparmio rispetto al baseline
            df['Costo_finale'] = df['Costo_prelievo'] - df['Ricavi_Immissione']
            df['risparmio_baseline'] = df['Costo_baseline'] - df['Costo_finale']

            # --- Aggregazioni ---
            costo_baseline = df['Costo_baseline'].sum()
            costo_prelievo = df['Costo_prelievo'].sum()
            risparmio_autoconsumo = df['risparmio_autoconsumo'].sum()
            risparmio_carica_PV = df['risparmio_carica_PV'].sum()
            risparmio_spostata = df['risparmio_spostata'].sum()
            risparmio_totale = df['risparmio_totale'].sum()
            ricavi_immissione = df['Ricavi_Immissione'].sum()
            costo_finale = df['Costo_finale'].sum()
            risparmio_baseline = df['risparmio_baseline'].sum()

            # --- CAPEX ---
            CAPEX_PV = pv_param['pv_size'] * pv_param['costo_unitario_kW']
            CAPEX_batt = E_nom_kWh * batt_param['costo_unitario_kWh']
            CAPEX_totale = CAPEX_PV + CAPEX_batt

            # --- OPEX annui ---
            OPEX_PV = pv_param['pv_size'] * pv_param['costo_unitario_manutenzione_kW']
            OPEX_batt = CAPEX_batt * batt_param['perc_manutenzione']
            OPEX_totale = OPEX_PV + OPEX_batt

            orizzonte_anni = int(sim_param['orizzonte_anni'])

            # --- Aging batteria e PV ---
            degrad_per_cycle = (1.0 - batt_param['C_EoL']) / batt_param['N_cicli_EoL']
            degrad_per_year = (1.0 - batt_param['C_EoL']) / batt_param['N_anni_EoL_calendar']
            degrad_PV_per_year = (1.0 - pv_param['P_EoL_PV']) / orizzonte_anni

            # --- Inizializzazione liste e variabili ---
            C_res_list = []
            P_res_list = []
            risparmio_totale_degradato_list = []
            flussi_cassa = [-CAPEX_totale]
            costi_attualizzati = 0
            energia_attualizzata = 0
            cumulato = 0
            payback = None

            # --- Loop sugli anni ---
            for anno in range(1, orizzonte_anni + 1):
                # --- Cycle aging ---
                df_anno = df.copy()
                df_anno['SOC_norm'] = df_anno['SOC'] / E_nom_kWh
                soc_series = df_anno['SOC_norm'].to_numpy()
                deltas = np.abs(np.diff(soc_series))
                EFC_annual = np.sum(deltas) / 2.0
                EFC_cum = EFC_annual * anno
                degr_cycle = EFC_cum * degrad_per_cycle

                # --- Calendar aging ---
                degr_cal = degrad_per_year * anno

                # --- Capacità residua batteria ---
                C_res_annual = max(batt_param['C_EoL'], 1.0 - (degr_cycle + degr_cal))
                C_res_list.append(C_res_annual)

                # --- Degrado PV ---
                P_res_annual = max(pv_param['P_EoL_PV'], 1.0 - degrad_PV_per_year * anno)
                P_res_list.append(P_res_annual)

                # --- Risparmi degradati ---
                risparmio_batt = (df['risparmio_spostata'] + df['risparmio_carica_PV']).sum()
                risparmio_batt_degrad = risparmio_batt * C_res_annual
                risparmio_pv = df['risparmio_autoconsumo'].sum()
                risparmio_pv_degrad = risparmio_pv * P_res_annual
                risparmio_totale_degradato = risparmio_batt_degrad + risparmio_pv_degrad
                risparmio_totale_degradato_list.append(risparmio_totale_degradato)

                # --- Flussi di cassa (per IRR) ---
                flussi_cassa.append(risparmio_totale_degradato - OPEX_totale)

                # --- LCOS ---
                E_scaricata_annua = df['E_scarica'].sum() * C_res_annual
                costo_energia_rete_annua = (df['E_carica_rete'] * df['prezzo']).sum()

                if anno == 1:
                    costi_attualizzati += (CAPEX_batt + OPEX_batt + costo_energia_rete_annua) / (
                            1 + sim_param['discount_rate']) ** anno
                else:
                    costi_attualizzati += (OPEX_batt + costo_energia_rete_annua) / (
                            1 + sim_param['discount_rate']) ** anno

                energia_attualizzata += E_scaricata_annua / (1 + sim_param['discount_rate']) ** anno

                # --- Payback ---
                if anno == 1:
                    cumulato += risparmio_totale_degradato - OPEX_totale - CAPEX_totale
                else:
                    cumulato += risparmio_totale_degradato - OPEX_totale

                if payback is None and cumulato >= 0:
                    payback = anno

            # --- Indicatori economici ---
            IRR_percent = npf.irr(flussi_cassa) * 100
            LCOS = costi_attualizzati / energia_attualizzata if energia_attualizzata > 0 else None
            ROI_percent = np.mean([(r - OPEX_totale) / CAPEX_totale * 100 for r in risparmio_totale_degradato_list])
            C_res_finale = C_res_list[-1]
            P_res_finale = P_res_list[-1]

            # --- Salvataggio risultati ---
            risultati.append({
                "Numero campi PV": pv_modules,
                "Picco coperto [%]": picco_coperto_percentuale,
                "Numero moduli batterie": n_BESS,
                "Capacità batteria [kWh]": E_nom_kWh,
                "Costo baseline [€]": round(costo_baseline, 2),
                "Risparmio Autoconsumo [€]": round(risparmio_autoconsumo, 2),
                "Risparmio carica PV [€]": round(risparmio_carica_PV, 2),
                "Risparmio shift [€]": round(risparmio_spostata, 2),
                "Ricavi PV immissione [€]": round(ricavi_immissione, 2),
                "Risparmio totale [€]": round(risparmio_totale, 2),
                "Risparmio annuo [€]": round(risparmio_baseline, 2),
                "Costo prelievo [€]": round(costo_prelievo, 2),
                "Costo finale [€]": round(costo_finale, 2),
                "Cicli_annuali": round(EFC_annual, 2),
                "Levelized_cost_of_storage": round(LCOS, 2),
                "ROI annuo medio [%]": round(ROI_percent, 2),
                "IRR [%]": round(IRR_percent, 2),
                "Payback period [anni]": payback,
                "CAPEX [€]": round(CAPEX_totale, 2),
                "CAPEX batteria [€]": round(CAPEX_batt, 2),
                "CAPEX PV [€]": round(CAPEX_PV, 2),
                "OPEX [€]": round(OPEX_totale, 2),
                "OPEX batteria [€]": round(OPEX_batt, 2),
                "OPEX PV [€]": round(OPEX_PV, 2)
            })

            df_risultati = pd.DataFrame(risultati)

# Calcola il Risparmio Netto
df_risultati['Risparmio Netto [€]'] = df_risultati['Risparmio annuo [€]'] - df_risultati['OPEX batteria [€]']
# Ordina i dati per Picco coperto e Numero moduli
df_risultati.sort_values(['Picco coperto [%]', 'Numero moduli batterie'], inplace=True)
# Calcola l'incremento marginale del Risparmio Netto
df_risultati['Delta Risparmio Netto [€]'] = df_risultati.groupby('Picco coperto [%]')['Risparmio Netto [€]'].diff()

# Trova il numero di moduli ottimale per ciascun Picco coperto
optimal_modules = {}

for picco, group in df_risultati.groupby('Picco coperto [%]'):
    # Condizione: incrementi marginali positivi e ROI decrescente ma > 0
    optimal = group.loc[group['Delta Risparmio Netto [€]'] < 0, 'Numero moduli batterie'].min()
    if pd.isna(optimal):
        optimal = group['Numero moduli batterie'].max()
    optimal_modules[picco] = optimal

df_risultati['Numero di moduli ottimale'] = df_risultati['Picco coperto [%]'].map(optimal_modules)

scenario = sim_param['scenario']
numero_PV = pv_param['n_pv_modules_list']

gradino = "no_gradino"
if sim_param['min_spread'] != 0:
    gradino = 'gradino'

os.makedirs("risultati_sizing", exist_ok=True)

nome_file = f"risultati_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}_{gradino}.csv"

percorso_file = os.path.join("risultati", nome_file)

# Salva i risultati
df.to_csv(percorso_file, index=False)

