import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from microgrid.PV import PVData


data = PVData()

df = data.load('2024-01-01 00:00:00', 10000, mode='future')

print(df.head())

plt.figure(figsize=(12, 5))
plt.plot(df.index, df['PV_aggr'], label='Power Output', color='blue')
plt.plot(dfs.index, dfs['PV_aggr'], label='Power Output', color='red')

plt.xlabel('Time')

plt.title('PV Power Output Over Time')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

def gestione_batteria_scenario_1_modificato(row, soc, E_usable, E_batt_max, batt_param, sim_param):
    """
    Logica 1 modificata:
    - Scarica in fascia 1 e 2 se carico > soglia e SOC > 0
    - Carica da PV possibile in tutte le fasce
    - Immissione in rete sempre possibile se PV in eccesso
    - Carica da rete solo in fascia 3 e se SOC < soglia minima
    """

    # --- Inizializzazione ---
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0
    PV_usato = 0.0

    carico = row['Carico_energia']
    fascia = row['Fascia']  # 1, 2 o 3

    # --- Autoconsumo PV ---
    PV_aggr = row['PV_aggr']
    carico_netto = max(carico - PV_aggr, 0)
    excess_PV = max(PV_aggr - carico, 0)
    PV_usato = min(carico, PV_aggr)

    # --- Scarica in fascia 1 e 2 ---
    if fascia in [1, 2] and carico_netto >= row['Soglia_picco'] and soc > 0:
        E_scarica = min(carico_netto - row['Soglia_picco'], soc, E_batt_max)
        soc -= E_scarica / batt_param['eta_discharge']

    # --- Carica da PV in tutte le fasce ---
    if excess_PV > 0:
        spazio = E_usable - soc
        if spazio > 0:
            E_carica_PV = min(excess_PV, spazio, E_batt_max)
            soc += E_carica_PV * batt_param['eta_charge']
            excess_PV -= E_carica_PV

        # Immissione in rete dell’eccesso
        if excess_PV > 0:
            Immissione = excess_PV

    # --- Carica da rete solo in fascia 3 ---
    if fascia == 3:
        target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable
        if soc < target_SOC_min:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio)
            soc += E_carica_rete * batt_param['eta_charge']

    # --- Energia prelevata a valle ---
    Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete

    return E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc

def gestione_batteria_scenario_2_modificato(row, soc, E_usable, E_batt_max, batt_param, sim_param):
    """
    Logica: gestione batteria con scarica in fascia costosa (F1, F2),
    carica da PV e carica da rete in F3 solo se spread F1-F3 è favorevole.
    """

    # Inizializzazione variabili
    E_carica_PV = 0.0
    E_carica_rete = 0.0
    E_scarica = 0.0
    Immissione = 0.0
    PV_usato = 0.0
    carico_netto = row['Carico_energia']
    fascia = row['Fascia']  # 1, 2 o 3

    # --- Gestione scarica in F1 e F2 (fasce costose) ---
    if fascia in [1, 2] and carico_netto >= row['Soglia_picco'] and soc > 0:
        # Scarica per ridurre prelievi in fascia costosa
        E_scarica = min(carico_netto - row['Soglia_picco'], soc, E_batt_max)
        soc -= E_scarica / batt_param['eta_discharge']

        # Se c’è produzione FV, immissione in rete dell’eccesso
        if row['PV_aggr'] > 0:
            Immissione = row['PV_aggr']

    # --- Gestione carica da PV (tutte le fasce) ---
    elif row['PV_aggr'] > 0:
        spazio = E_usable - soc
        if spazio > 0:
            # Carico la batteria da PV
            E_carica_PV = min(row['PV_aggr'], spazio, E_batt_max)
            soc += E_carica_PV * batt_param['eta_charge']
            excess_PV = row['PV_aggr'] - E_carica_PV

            # Autoconsumo: uso PV per il carico locale
            if excess_PV > 0:
                PV_usato = min(excess_PV, row['Carico_energia'])
                carico_netto = max(row['Carico_energia'] - PV_usato, 0)
                excess_PV -= PV_usato

            # Immissione in rete dell'eccesso
            if excess_PV > 0:
                Immissione = excess_PV

        else:
            # Batteria piena → autoconsumo e immissione diretta
            PV_usato = min(row['PV_aggr'], row['Carico_energia'])
            carico_netto = max(row['Carico_energia'] - PV_usato, 0)
            Immissione = max(row['PV_aggr'] - PV_usato, 0)

    # --- Gestione carica da rete (solo F3, economica) ---
    elif fascia == 3:
        target_SOC_min = sim_param['soglia_soc'] / 100 * E_usable
        # Spread favorevole = differenza prezzo F1-F3 sopra soglia minima
        spread_ok = row['spread_giornaliero'] >= sim_param['min_spread']

        # Carica solo se SOC basso, spread alto e carico sotto soglia
        if soc < target_SOC_min and row['Carico_energia'] < row['Soglia_picco'] and spread_ok:
            spazio = target_SOC_min - soc
            E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
            soc += E_carica_rete * batt_param['eta_charge']

    # --- Energia prelevata a valle ---
    Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete

    return E_carica_PV, E_carica_rete, E_scarica, Immissione, PV_usato, Prelievo, soc