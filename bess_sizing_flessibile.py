import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import configparser
import numpy_financial as npf
import locale
from mpl_toolkits.mplot3d import Axes3D

caso_studio = 'tesi'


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
        if rank_giornaliero >= row['rank_max_giornaliero'] - (sim_param['numero_fasce_min'] - 1) \
                and soc < target_SOC_min and row['Carico_energia'] < row['Soglia_picco'] and row['spread_giornaliero'] < \
                sim_param['min_spread']:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
            soc += E_carica_rete * batt_param['eta_charge']

    # Energia prelevata a valle
    Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete

    return E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc


def gestione_batteria_scenario_3(row, soc_kwh, E_usable, E_batt_max, batt_param, sim_param):
    load = row['Carico_energia']
    pv = row['PV_aggr']

    PV_usato = min(load, pv)

    surplus_pv = max(pv - load, 0)
    deficit = max(load - pv, 0)

    # =========================
    # LIMITI FISICI
    # =========================
    soc_kwh = max(0, min(E_usable, soc_kwh))

    # =========================
    # SCARICA
    # =========================
    E_scarica = min(deficit, soc_kwh, E_batt_max)
    soc_kwh -= E_scarica / batt_param['eta_discharge']

    # =========================
    # CARICA PV
    # =========================
    spazio = E_usable - soc_kwh
    E_carica_PV = min(surplus_pv, spazio, E_batt_max)
    soc_kwh += E_carica_PV * batt_param['eta_charge']

    surplus_pv -= E_carica_PV

    # =========================
    # IMMISSIONE
    # =========================
    Immissione = surplus_pv

    # =========================
    # PRELIEVO
    # =========================
    Prelievo = max(0, deficit - E_scarica)

    return (
        E_carica_PV,
        0.0,
        E_scarica,
        Immissione,
        PV_usato,
        Prelievo,
        soc_kwh
    )


def gestione_batteria_scenario_4(row, soc, E_usable, E_batt_max, batt_param, sim_param):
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
    if carico_netto >= row['Soglia_picco'] and soc > 0:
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


def reference_truth_layer(row, soc, E_usable, E_batt_max, batt_param, sim_param):
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0
    PV_usato = 0.0
    Prelievo = 0.0

    battery_energy = row.get('battery_energy', 0.0)
    network_energy = row.get('network_energy', 0.0)

    if battery_energy < 0:
        E_scarica = -battery_energy
    else:
        E_carica_rete = battery_energy

    if network_energy < 0:
        Prelievo = -network_energy
    else:
        Immissione = network_energy

    soc = row.get('soc', soc)

    if soc <= 1.0:
        soc = soc * 100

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
soc_min_limit = batt_param.get('SOC_min', 0.1)
soc_max_limit = batt_param.get('SOC_max', 0.9)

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
dati_carico = pd.read_csv(f"data/dati_input/{caso_studio}/dataset_carico.csv")
dati_carico["Time"] = pd.to_datetime(
    dati_carico["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

dati_PV = pd.read_csv(f"data/dati_input/{caso_studio}/dataset_PV.csv")
dati_PV["Time"] = pd.to_datetime(
    dati_PV["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

dati_bollette = pd.read_csv(f"data/dati_input/{caso_studio}/dataset_prezzi.csv")
dati_bollette["Time"] = pd.to_datetime(
    dati_bollette["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

funzioni_batteria = {
    1: gestione_batteria_scenario_1,
    2: gestione_batteria_scenario_2,
    3: gestione_batteria_scenario_3,
    4: gestione_batteria_scenario_4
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
    .dropna()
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
                df.at[i, 'SOC'] = soc / E_usable * 100
                #df.at[i, 'SOC'] = soc_kwh / E_usable * 100
            df['E_carica'] = df['E_carica_PV'] + df['E_carica_rete']
            df.to_csv(f"risultati_{caso_studio}.csv")

            # =========================
            # KPI TECNICI BATTERIA
            # =========================

            # --- Utilization batteria ---
            E_scaricata_tot = df['E_scarica'].sum()

            giorni = (
                             df['Time'].iloc[-1] - df['Time'].iloc[0]
                     ).days + 1

            utilization = (
                E_scaricata_tot / (E_usable * giorni)
                if E_usable > 0 else 0
            )

            # =========================
            # Equivalent Full Cycles
            # =========================

            EFC_total = (
                E_scaricata_tot / E_usable
                if E_usable > 0 else 0
            )

            EFC_day = (
                EFC_total / giorni
                if giorni > 0 else 0
            )

            EFC_year = EFC_day * 365

            # =========================
            # Time utilization
            # =========================

            active_mask = (
                    (df['E_carica'] > 0) |
                    (df['E_scarica'] > 0)
            )

            time_utilization = (
                active_mask.sum() / len(df)
                if len(df) > 0 else 0
            )

            # =========================
            # Energy throughput
            # =========================

            throughput = (
                    df['E_carica'].sum() +
                    df['E_scarica'].sum()
            )

            throughput_day = (
                throughput / giorni
                if giorni > 0 else 0
            )

            # =========================
            # REQUIRED PEAK SHAVING
            # =========================

            # Picco che avresti senza batteria
            peak_original = df['Carico_netto']

            # Picco residuo con batteria
            peak_rete = df['Prelievo_rete']

            # Riduzione ottenuta
            peak_removed = np.maximum(
                peak_original - peak_rete,
                0
            ).sum()

            # Riduzione richiesta fino alla soglia
            peak_target = np.maximum(
                peak_original - df['Soglia_picco'],
                0
            ).sum()

            peak_shaving = min(
                peak_removed / peak_target,
                1
            ) if peak_target > 0 else 0
            # =========================
            # Violazione soglia picco
            # =========================

            violazioni_picco = np.maximum(
                df['Prelievo_rete'] - df['Soglia_picco'],
                0
            )

            energia_violazioni_picco = violazioni_picco.sum()

            peak_violation = (
                energia_violazioni_picco /
                df['Carico_energia'].sum()
                if df['Carico_energia'].sum() > 0 else 0
            )

            # =========================
            # COSTI E RISPARMI
            # =========================

            df['Costo_baseline'] = (
                    df['Carico_energia'] *
                    df['prezzo']
            )

            df['Costo_prelievo'] = (
                    df['Prelievo_rete'] *
                    df['prezzo']
            )

            df['risparmio_autoconsumo'] = (
                    df['Autoconsumo'] *
                    df['prezzo']
            )

            df['risparmio_carica_PV'] = (
                    df['E_carica_PV'] *
                    df['prezzo_min_giornaliero']
            )

            df['costo_carica_rete'] = (
                    df['E_carica_rete'] *
                    df['prezzo_min_giornaliero']
            )

            # arbitraggio / peak shaving economico
            df['risparmio_spostata'] = (
                    df['E_carica_rete'] *
                    (
                            df['prezzo_max_giornaliero']
                            -
                            df['prezzo']
                    )
            )

            df['Ricavi_Immissione'] = (
                    df['Immissione'] *
                    df['Prezzo_vendita']
            )

            df['risparmio_totale'] = (
                    df['risparmio_autoconsumo']
                    +
                    df['risparmio_carica_PV']
                    +
                    df['risparmio_spostata']
            )

            df['Costo_finale'] = (
                    df['Costo_prelievo']
                    -
                    df['Ricavi_Immissione']
            )

            df['risparmio_baseline'] = (
                    df['Costo_baseline']
                    -
                    df['Costo_finale']
            )

            # =========================
            # AGGREGAZIONI
            # =========================

            costo_baseline = df['Costo_baseline'].sum()
            costo_prelievo = df['Costo_prelievo'].sum()

            risparmio_autoconsumo = df['risparmio_autoconsumo'].sum()
            risparmio_carica_PV = df['risparmio_carica_PV'].sum()
            risparmio_spostata = df['risparmio_spostata'].sum()

            risparmio_totale = df['risparmio_totale'].sum()

            ricavi_immissione = df['Ricavi_Immissione'].sum()

            costo_finale = df['Costo_finale'].sum()

            risparmio_baseline = df['risparmio_baseline'].sum()

            # =========================
            # CAPEX / OPEX
            # =========================

            CAPEX_PV = (
                    pv_param['pv_size'] *
                    pv_param['costo_unitario_kW']
            )

            CAPEX_batt = (
                    E_nom_kWh *
                    batt_param['costo_unitario_kWh']
            )

            CAPEX_totale = (
                    CAPEX_PV +
                    CAPEX_batt
            )

            OPEX_PV = (
                    pv_param['pv_size'] *
                    pv_param['costo_unitario_manutenzione_kW']
            )

            OPEX_batt = (
                    CAPEX_batt *
                    batt_param['perc_manutenzione']
            )

            OPEX_totale = (
                    OPEX_PV +
                    OPEX_batt
            )

            # =========================
            # AGING
            # =========================

            orizzonte_anni = int(
                sim_param['orizzonte_anni']
            )

            degrad_per_cycle = (
                                       1.0 - batt_param['C_EoL']
                               ) / batt_param['N_cicli_EoL']

            degrad_per_year = (
                                      1.0 - batt_param['C_EoL']
                              ) / batt_param['N_anni_EoL_calendar']

            degrad_PV_per_year = (
                                         1.0 - pv_param['P_EoL_PV']
                                 ) / orizzonte_anni

            C_res_list = []
            P_res_list = []

            risparmio_totale_degradato_list = []

            flussi_cassa = [-CAPEX_totale]

            costi_attualizzati = 0
            energia_attualizzata = 0

            cumulato = 0
            payback = None

            EFC_cum = 0

            # =========================
            # LOOP ANNI
            # =========================

            for anno in range(1, orizzonte_anni + 1):

                E_scaricata_annua = (
                    df['E_scarica'].sum()
                )

                EFC_annual = (
                    E_scaricata_annua / E_usable
                    if E_usable > 0 else 0
                )

                EFC_cum += EFC_annual

                degr_cycle = (
                        EFC_cum *
                        degrad_per_cycle
                )

                degr_cal = (
                        degrad_per_year *
                        anno
                )

                # degrado solo energetico
                C_res_annual = max(
                    batt_param['C_EoL'],
                    1 -
                    degr_cycle -
                    degr_cal
                )

                C_res_list.append(
                    C_res_annual
                )

                P_res_annual = max(
                    pv_param['P_EoL_PV'],
                    1 -
                    degrad_PV_per_year *
                    anno
                )

                P_res_list.append(
                    P_res_annual
                )

                # risparmi degradati

                risparmio_batt = (
                        df['risparmio_spostata']
                        +
                        df['risparmio_carica_PV']
                ).sum()

                risparmio_batt_degrad = (
                        risparmio_batt *
                        C_res_annual
                )

                risparmio_pv_degrad = (
                        df['risparmio_autoconsumo'].sum()
                        *
                        P_res_annual
                )

                risparmio_totale_degradato = (
                        risparmio_batt_degrad
                        +
                        risparmio_pv_degrad
                )

                risparmio_totale_degradato_list.append(
                    risparmio_totale_degradato
                )

                flussi_cassa.append(
                    risparmio_totale_degradato
                    -
                    OPEX_totale
                )

                # LCOS

                E_scaricata_annua_degradata = (
                        df['E_scarica'].sum()
                        *
                        C_res_annual
                )

                costo_energia_rete_annua = (
                        df['E_carica_rete']
                        *
                        df['prezzo']
                ).sum()

                if anno == 1:

                    costi_attualizzati += (
                                                  CAPEX_batt +
                                                  OPEX_batt +
                                                  costo_energia_rete_annua
                                          ) / (
                                                  1 + sim_param['discount_rate']
                                          ) ** anno

                else:

                    costi_attualizzati += (
                                                  OPEX_batt +
                                                  costo_energia_rete_annua
                                          ) / (
                                                  1 + sim_param['discount_rate']
                                          ) ** anno

                energia_attualizzata += (
                        E_scaricata_annua_degradata /
                        (
                                1 + sim_param['discount_rate']
                        ) ** anno
                )

                # payback

                if anno == 1:

                    cumulato += (
                            risparmio_totale_degradato
                            -
                            OPEX_totale
                            -
                            CAPEX_totale
                    )

                else:

                    cumulato += (
                            risparmio_totale_degradato
                            -
                            OPEX_totale
                    )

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
                "Cicli_annuali": round(EFC_year, 2),
                "LCOS": round(LCOS, 2),
                "ROI annuo medio [%]": round(ROI_percent, 2),
                "IRR [%]": round(IRR_percent, 2),
                "Payback period [anni]": payback,
                "CAPEX [€]": round(CAPEX_totale, 2),
                "CAPEX batteria [€]": round(CAPEX_batt, 2),
                "CAPEX PV [€]": round(CAPEX_PV, 2),
                "OPEX [€]": round(OPEX_totale, 2),
                "OPEX batteria [€]": round(OPEX_batt, 2),
                "OPEX PV [€]": round(OPEX_PV, 2),
                "Utilization batteria [%]": round(utilization * 100, 2),
                "Peak shaving [%]": round(peak_shaving * 100, 2),
                "Peak violation [%]": round(peak_violation * 100, 2),
                "Time utilization [%]": round(time_utilization * 100, 2),
                "Throughput giornaliero [kWh/day]": round(throughput_day, 2),
            })

            df_risultati = pd.DataFrame(risultati)

scenario = sim_param['scenario']
numero_PV = pv_param['n_pv_modules_list']

gradino = "0"
if sim_param['min_spread'] != 0:
    gradino = 'gradino'

nome_file = f"risultati_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}_{gradino}_fasce.csv"

# Salva i risultati
df_risultati.to_csv(nome_file, index=False)

# Lista delle soglie e dei n_BESS testati
picchi = df_risultati["Picco coperto [%]"].unique()
n_bess_list = df_risultati["Numero moduli batterie"].unique()

# --- 1. Risparmio vs n_BESS per diverse soglie ---
plt.figure(figsize=(10, 6))
markers = ["o", "s", "D", "^", "v", "<", ">", "p"]
for i, picco in enumerate(picchi):
    subset = df_risultati[df_risultati["Picco coperto [%]"] == picco]
    plt.plot(subset["Numero moduli batterie"], subset["Risparmio annuo [€]"] / 1000,
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{int(picco)}%")
plt.xlabel("Number of batteries", fontsize=12)
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.3f')
)
plt.ylabel("Savings (k€)", fontsize=12)
plt.xticks(n_bess_list)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Shaved peak", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/risparmio_vs_BESS_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 2. Risparmio vs Soglia per diversi n_BESS ---
plt.figure(figsize=(10, 6))
for i, n_bess in enumerate(n_bess_list):
    subset = df_risultati[df_risultati["Numero moduli batterie"] == n_bess]
    plt.plot(subset["Picco coperto [%]"], subset["Risparmio annuo [€]"] / 1000,
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{n_bess} ")
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.3f')
)
plt.xlabel("Shaved peak (%)", fontsize=12)
plt.ylabel("Savings (k€)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Number of BESSs", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/risparmio_vs_soglia_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()


# Pivot della tabella
pivot = df_risultati.pivot(
    index="Picco coperto [%]",
    columns="Numero moduli batterie",
    values="Risparmio annuo [€]"
) / 1000   # k€

# Coordinate
X, Y = np.meshgrid(pivot.columns, pivot.index)
Z = pivot.values

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, Z,
    cmap='viridis',
    alpha=0.75,
    edgecolor='none'
)

ax.scatter(
    X, Y, Z,
    color='black',
    s=35
)

fig.colorbar(surf, pad=0.1, label="Savings (k€)")

ax.set_xlabel("Number of batteries")
ax.set_ylabel("Shaved peak (%)")
ax.set_zlabel("Savings (k€)")

ax.view_init(28, -50)

plt.tight_layout()
plt.show()

# Pivot table
pivot = df_risultati.pivot(
    index="Picco coperto [%]",
    columns="Numero moduli batterie",
    values="Peak shaving [%]"
)

X, Y = np.meshgrid(pivot.columns, pivot.index)
Z = pivot.values

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, Z,
    cmap='viridis',
    edgecolor='none',
    alpha=0.8
)

ax.scatter(X, Y, Z, color='black', s=35)

ax.set_xlabel("Number of batteries")
ax.set_ylabel("Shaved peak (%)")
ax.set_zlabel("Peak coverage (%)")

fig.colorbar(surf, shrink=0.6, aspect=12, label="Peak coverage (%)")

ax.view_init(elev=28, azim=-50)

plt.tight_layout()

plt.savefig(
    f"immagini_presentazione/immagini_finali/coverage_3D_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png",
    dpi=300
)

plt.show()

pivot = df_risultati.pivot(
    index="Picco coperto [%]",
    columns="Numero moduli batterie",
    values="LCOS"
)

X, Y = np.meshgrid(pivot.columns, pivot.index)
Z = pivot.values

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, Z,
    cmap='plasma',
    edgecolor='none',
    alpha=0.8
)

ax.scatter(X, Y, Z, color='black', s=35)

ax.set_xlabel("Number of batteries")
ax.set_ylabel("Shaved peak (%)")
ax.set_zlabel("LCOS (€/kWh)")

fig.colorbar(surf, shrink=0.6, aspect=12, label="LCOS (€/kWh)")

ax.view_init(elev=28, azim=-50)

plt.tight_layout()

plt.savefig(
    f"immagini_presentazione/immagini_finali/LCOS_3D_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png",
    dpi=300
)

plt.show()

pivot = df_risultati.pivot(
    index="Picco coperto [%]",
    columns="Numero moduli batterie",
    values="Utilization batteria [%]"
)

X, Y = np.meshgrid(pivot.columns, pivot.index)
Z = pivot.values

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, Z,
    cmap='cividis',
    edgecolor='none',
    alpha=0.8
)

ax.scatter(X, Y, Z, color='black', s=35)

ax.set_xlabel("Number of batteries")
ax.set_ylabel("Shaved peak (%)")
ax.set_zlabel("Utilization (%)")

fig.colorbar(surf, shrink=0.6, aspect=12, label="Utilization (%)")

ax.view_init(elev=28, azim=-50)

plt.tight_layout()

plt.savefig(
    f"immagini_presentazione/immagini_finali/utilization_3D_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png",
    dpi=300
)

plt.show()


# Pivot table
pivot = df_risultati.pivot(
    index="Picco coperto [%]",
    columns="Numero moduli batterie",
    values="Risparmio annuo [€]"
) / 1000   # Convert to k€

# Meshgrid
X, Y = np.meshgrid(pivot.columns, pivot.index)
Z = pivot.values

# Figure
fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

# Surface
surf = ax.plot_surface(
    X,
    Y,
    Z,
    cmap='viridis',
    edgecolor='none',
    alpha=0.8
)

# Experimental points
ax.scatter(
    X,
    Y,
    Z,
    color='black',
    s=35
)

# Labels
ax.set_xlabel("Number of batteries")
ax.set_ylabel("Shaved peak (%)")
ax.set_zlabel("Annual savings (k€)")

# Camera angle (same as the other figures)
ax.view_init(elev=25, azim=-55)

# Aspect ratio
ax.set_box_aspect((1.2, 1, 0.8))

# Colorbar
fig.colorbar(
    surf,
    shrink=0.6,
    aspect=12,
    label="Annual savings (k€)"
)

plt.tight_layout()

plt.savefig(
    f"immagini_presentazione/immagini_finali/savings_3D_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --- 3. Copertura vs n_BESS per diverse soglie ---
plt.figure(figsize=(10, 6))
markers = ["o", "s", "D", "^", "v", "<", ">", "p"]
for i, picco in enumerate(picchi):
    subset = df_risultati[df_risultati["Picco coperto [%]"] == picco]
    plt.plot(subset["Numero moduli batterie"], subset["Peak shaving [%]"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{int(picco)}%")
plt.xlabel("Number of batteries", fontsize=12)
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.ylabel("Peaks coverage (k€)", fontsize=12)
plt.xticks(n_bess_list)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Shaved peak", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/coverage_vs_BESS_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 4. Copertura picchi vs Soglia per diversi n_BESS ---
plt.figure(figsize=(10, 6))
for i, n_bess in enumerate(n_bess_list):
    subset = df_risultati[df_risultati["Numero moduli batterie"] == n_bess]
    plt.plot(subset["Picco coperto [%]"], subset["Peak shaving [%]"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{n_bess} ")
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.xlabel("Shaved peak (%)", fontsize=12)
plt.ylabel("Peaks coverage (k€)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Number of BESSs", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/coverage_vs_soglia_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 5. LCOS vs n_BESS per diverse soglie ---
plt.figure(figsize=(10, 6))
markers = ["o", "s", "D", "^", "v", "<", ">", "p"]
for i, picco in enumerate(picchi):
    subset = df_risultati[df_risultati["Picco coperto [%]"] == picco]
    plt.plot(subset["Numero moduli batterie"], subset["LCOS"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{int(picco)}%")
plt.xlabel("Number of batteries", fontsize=12)
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.ylabel("LCOS (k€/kWh)", fontsize=12)
plt.xticks(n_bess_list)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Shaved peak", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/LCOS_vs_BESS_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 6. LCOS picchi vs Soglia per diversi n_BESS ---
plt.figure(figsize=(10, 6))
for i, n_bess in enumerate(n_bess_list):
    subset = df_risultati[df_risultati["Numero moduli batterie"] == n_bess]
    plt.plot(subset["Picco coperto [%]"], subset["LCOS"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{n_bess} ")
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.xlabel("Shaved peak (%)", fontsize=12)
plt.ylabel("LCOS (€/kWh)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Number of BESSs", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/LCOS_vs_soglia_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 7. Utilization vs n_BESS per diverse soglie ---
plt.figure(figsize=(10, 6))
markers = ["o", "s", "D", "^", "v", "<", ">", "p"]
for i, picco in enumerate(picchi):
    subset = df_risultati[df_risultati["Picco coperto [%]"] == picco]
    plt.plot(subset["Numero moduli batterie"], subset["Utilization batteria [%]"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{int(picco)}%")
plt.xlabel("Number of batteries", fontsize=12)
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.ylabel("Utilization (%)", fontsize=12)
plt.xticks(n_bess_list)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Shaved peak", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/utilization_vs_BESS_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()

# --- 8. Copertura picchi vs Soglia per diversi n_BESS ---
plt.figure(figsize=(10, 6))
for i, n_bess in enumerate(n_bess_list):
    subset = df_risultati[df_risultati["Numero moduli batterie"] == n_bess]
    plt.plot(subset["Picco coperto [%]"], subset["Utilization batteria [%]"],
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{n_bess} ")
plt.gca().yaxis.set_major_formatter(
    FormatStrFormatter('%.2f')
)
plt.xlabel("Shaved peak (%)", fontsize=12)
plt.ylabel("Utilization (%)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Number of BESSs", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(
    f"immagini_presentazione/immagini_finali/utilization_vs_soglia_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}.png")
plt.show()


locale.setlocale(locale.LC_TIME, 'en_US.UTF-8')
df['AnnoMese'] = df['Time'].dt.to_period('M')

colors_map = {1: 'tomato', 2: 'gold', 3: 'skyblue'}
legend_elements = [
    Line2D([0], [0], color=colors_map[i], lw=2, label=f'Load Fascia {i}')
    for i in [1, 2, 3]
]

E_bess_max = E_nom_kWh

for periodo, gruppo in df.groupby('AnnoMese'):
    df_plot = gruppo.sort_values('Time').set_index('Time')
    df_plot['E_carica'] = df_plot['E_carica_PV'] + df_plot['E_carica_rete']
    df_plot = df_plot.fillna(method='ffill')

    x = mdates.date2num(df_plot.index.to_pydatetime())
    y = df_plot['Carico_energia'].values
    fascia = df_plot['fascia'].values
    mask_nan = pd.isna(fascia)

    # Segmenti colorati per fascia
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    segment_colors = [colors_map[f] for f in fascia[:-1]]

    fig, (ax, ax2) = plt.subplots(nrows=2, figsize=(15, 10), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1]})

    # --- Carico netto al netto del PV ---
    df_plot['Carico_netto_PV'] = df_plot['Carico_energia']
    if 'PV_aggr' in df_plot.columns:
        df_plot['Carico_netto_PV'] -= df_plot['PV_aggr']
    ax.plot(df_plot.index, df_plot['Carico_netto_PV'],
            color='green', linewidth=2, label='Net Load')

    # --- Carico finale con batteria ---
    # if 'E_scarica' in df_plot.columns and 'E_carica' in df_plot.columns:
    #   df_plot['Carico_finale'] = (
    #          df_plot['Carico_netto_PV'] - df_plot['E_scarica'] + df_plot['E_carica']
    # )
    # ax.plot(df_plot.index, df_plot['Carico_finale'],
    #       color='green', linewidth=2, label='Carico + PV + BESS')

    # --- Curva Prelievo ---
    # if 'Prelievo_rete' in df_plot.columns:
    #   ax.plot(df_plot.index, df_plot['Prelievo_rete'], color='green', linestyle='-', linewidth=2,
    #          label='Prelievo da rete')

    # --- Linee colorate per fasce ---
    ax.add_collection(LineCollection(segments, colors=segment_colors,
                                     linewidth=1.8, alpha=0.6))

    # --- Curva PV ---
    if 'PV_aggr' in df_plot.columns:
        ax.plot(df_plot.index, df_plot['PV_aggr'], color='pink', linestyle='--', linewidth=2,
                label='PV')

    # --- Immissione ---
    if 'Immissione' in df_plot.columns:
        ax.plot(df_plot.index, -df_plot['Immissione'], color='blue', linestyle='-', linewidth=2,
                label='Grid Immission')

    # --- Soglia giornaliera ---
    if 'Soglia_picco' in df_plot.columns:
        ax.plot(df_plot.index, df_plot['Soglia_picco'],
                color='orange', linestyle='-.', label='Daily threshold')
        soglia = df_plot['Soglia_picco'].values
    else:
        soglia = np.zeros(len(df_plot))

    # --- Energia scaricata/caricata ---
    if 'E_scarica' in df_plot.columns:
        ax.fill_between(df_plot.index, soglia, soglia + df_plot['E_scarica'],
                        color='red', alpha=0.3, label='Discharge Energy')
    if 'E_carica' in df_plot.columns:
        ax.fill_between(df_plot.index, soglia, soglia - df_plot['E_carica'],
                        color='green', alpha=0.3, label='Charged Energy')

    if 'Prelievo_rete' in df_plot.columns:
        ax.plot(df_plot.index, df_plot['Prelievo_rete'],
                color='purple', linestyle='-', label='Grid Import')

    # --- Asse principale ---
    ax.set_xlim(df_plot.index.min(), df_plot.index.max())
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.set_ylabel("Energy [kWh]")
    #ax.set_title(f"Andamento carico - {n_BESS} moduli - picco coperto {picco_coperto_percentuale} % - {periodo}")

    # --- Legenda corretta ---
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        legend_elements + handles,
        [h.get_label() for h in legend_elements] + labels,
        fontsize=12
    )

    # SUBPLOT del SOC%
    if 'SOC' in df_plot.columns:
        df_plot['SOC_scaled'] = 10 + (df_plot['SOC'] / 100) * 80

        ax2.plot(df_plot.index, df_plot['SOC'],
                 color='purple', linewidth=2, label='SoC')

        ax2.set_ylabel("SoC [%]")
        ax2.set_ylim(0, 100)
        ax2.legend(fontsize=12, loc='upper right')

    # --- X shared ---
    fig.autofmt_xdate()
    ax2.set_xlabel("Time 15'")

    plt.tight_layout()
    plt.savefig(
        f"immagini_presentazione/immagini_finali/operation_{caso_studio}_Scenario_{scenario}_PV_{numero_PV}_{periodo}.png")
    plt.show()
