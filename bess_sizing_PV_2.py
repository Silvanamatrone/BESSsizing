import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import configparser
import numpy_financial as npf
import seaborn as sns

dati_carico = pd.read_csv("dataset_carico.csv")
dati_carico["Time"] = pd.to_datetime(
    dati_carico["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )
print(max(dati_carico['Carico_energia']))

dati_PV = pd.read_csv("dataset_PV.csv")
dati_PV["Time"] = pd.to_datetime(
    dati_PV["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

dati_bollette = pd.read_csv("dataset_bollette.csv")
dati_bollette["Time"] = pd.to_datetime(
    dati_bollette["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )


def get_list(config, section, option, type_func=float):
    raw_value = config.get(section, option)
    return [type_func(x.strip()) for x in raw_value.split(",")]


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
    "n_pv_modules_list": get_list(config, "pv", "pv_modules_list", int),
    "pv_size_campo": config.getfloat("pv", "pv_size_campo", fallback=0.0),
    "pv_size_ref": config.getfloat("pv", "pv_size_ref"),
    "costo_unitario_kW": config.getfloat("pv", "costo_unitario_kW"),
    "perc_manutenzione": config.getfloat("pv", "perc_manutenzione")
}

sim_param = {
    "delta_t": config.getfloat("sim", "delta_t"),
    "n_BESS_list": get_list(config, "sim", "n_BESS_list", int),
    "picco_coperto_percentuali": get_list(config, "sim", "picco_coperto_percentuali", float),
    "soglia_soc": config.getfloat("sim", "soglia_soc"),
    "numero_fasce_max": config.getfloat("sim", "numero_fasce_max"),
    "numero_fasce_min": config.getfloat("sim", "numero_fasce_min"),
    "picco_carico": config.getfloat("sim", "picco_carico"),
    "picco_carico_ref": config.getfloat("sim", "picco_carico_ref"),
    "orizzonte_anni": config.getint("sim", "orizzonte_anni"),

}

sim_param['carico_perc'] = sim_param['picco_carico'] / sim_param['picco_carico_ref']

dati_carico['Carico_energia'] = dati_carico['Carico_energia'] * sim_param['carico_perc']

df_dati = (
    dati_carico
    .merge(dati_PV, on="Time", how="outer")
    .merge(dati_bollette, on="Time", how="outer")
    .sort_values("Time")
    .reset_index(drop=True)
)

# todo: dati PV da API

risultati = []

for picco_coperto_percentuale in sim_param['picco_coperto_percentuali']:
    for n_BESS in sim_param['n_BESS_list']:

        for pv_modules in pv_param['n_pv_modules_list']:
            df = df_dati.copy()

            if pv_param['pv_modulare']:
                pv_param['pv_size'] = pv_param['pv_size_campo'] * pv_modules
                pv_param['pv_perc'] = pv_param['pv_size'] / pv_param['pv_size_ref']

            df['PV_aggr'] = df['PV_aggr'] * pv_param['pv_perc']

            soglia_percentuale = 1 - picco_coperto_percentuale
            P_batt_max = batt_param["Potenza_nominale_sing"] * n_BESS
            E_batt_max = P_batt_max * sim_param['delta_t']
            E_nom_kWh = batt_param["Capacita_accumulo_nom_sing"] * n_BESS
            E_usable = E_nom_kWh * batt_param['DoD']
            SOC_start = batt_param['SOC_init'] * E_usable

            SOC_series = []
            soc = SOC_start
            E_carica_list = []
            E_scarica_list = []
            Immissione_list = []
            E_carica_PV_list = []
            E_carica_rete_list = []
            Prelievo_list = []
            energia_spostata_series = []

            risparmio_spostamento_series = []
            risparmio_carica_PV_series = []
            risparmio_PV_usato_series = []

            df['Data'] = df['Time'].dt.date
            df['Mese'] = df['Time'].dt.to_period('M')
            df['Picco_giornaliero'] = df.groupby('Data')['Carico_energia'].transform('max')
            df['prezzo_max_giornaliero'] = df.groupby('Data')['prezzo'].transform('max')
            df['prezzo_min_giornaliero'] = df.groupby('Data')['prezzo'].transform('min')
            df["rank_giornaliero"] = df.groupby("Data")["prezzo"].rank(method="dense", ascending=False)
            df["rank_max_giornaliero"] = df.groupby("Data")["rank_giornaliero"].transform("max")
            df['Soglia_picco'] = df['Picco_giornaliero'] * soglia_percentuale

            # Soglia SOC per carica nella fascia minima
            target_SOC_min = sim_param['soglia_soc'] * E_usable

            for i, row in df.iterrows():
                # --- Inizializza variabili per ogni step ---
                E_carica_PV = 0.0
                E_carica_rete = 0.0
                E_scarica = 0.0
                Immissione = 0.0

                risparmio_spostata = 0.0
                risparmio_carica_PV = 0.0
                risparmio_PV_usato = 0.0

                carico_netto = row['Carico_energia']

                if row['prezzo_max_giornaliero'] == row['prezzo_min_giornaliero']:
                    df.at[i, 'rank_giornaliero'] = 100

                if row['rank_giornaliero'] <= sim_param['numero_fasce_max'] and row['Carico_energia'] >= row[
                    'Soglia_picco']:
                    # Scarica solo in fascia costosa
                    E_scarica = min(row['Carico_energia'] - row['Soglia_picco'], soc, E_batt_max)
                    soc -= E_scarica
                    if row['PV_aggr'] > 0:
                        Immissione = row['PV_aggr']

                elif row['PV_aggr'] > 0:
                    # Carica da PV
                    spazio = E_usable - soc
                    if spazio > 0:
                        E_carica_PV = min(row['PV_aggr'], spazio)
                        soc += E_carica_PV * batt_param['eta_charge']
                        excess_PV = row['PV_aggr'] - E_carica_PV
                        risparmio_carica_PV = E_carica_PV * row['prezzo_min_giornaliero']

                        # Autoconsumo
                        if excess_PV > 0:
                            carico_netto = max(row['Carico_energia'] - excess_PV, 0)
                            PV_usato = min(excess_PV, row['Carico_energia'])
                            risparmio_PV_usato = PV_usato * row['prezzo']
                            excess_PV = max(excess_PV - PV_usato, 0)

                        # Immissione in rete
                        if excess_PV > 0:
                            Immissione = excess_PV

                    else:
                        carico_netto = max(row['Carico_energia'] - row['PV_aggr'], 0)
                        PV_usato = min(row['PV_aggr'], row['Carico_energia'])
                        excess_PV = max(row['PV_aggr'] - PV_usato, 0)
                        Immissione = excess_PV

                else:
                    if row['rank_giornaliero'] >= row['rank_max_giornaliero'] - (sim_param['numero_fasce_min'] - 1) \
                            and soc < target_SOC_min and row['Carico_energia'] < row['Soglia_picco']:
                        # Carica da rete solo in fascia economica
                        spazio = target_SOC_min - soc
                        E_carica_rete = min(E_batt_max, spazio, row['Soglia_picco'] - row['Carico_energia'])
                        soc += E_carica_rete * batt_param['eta_charge']

                Prelievo = max(0, carico_netto - E_scarica) + E_carica_rete
                risparmio_spostata = (E_scarica - E_carica_rete) * row['prezzo']

                # --- Append valori alle serie ---
                SOC_series.append(soc)
                E_carica_PV_list.append(E_carica_PV)
                E_carica_rete_list.append(E_carica_rete)
                E_scarica_list.append(E_scarica)
                Immissione_list.append(Immissione)
                Prelievo_list.append(Prelievo)
                risparmio_spostamento_series.append(risparmio_spostata)
                risparmio_carica_PV_series.append(risparmio_carica_PV)
                risparmio_PV_usato_series.append(risparmio_PV_usato)

            # --- Aggiorna DataFrame ---
            df['SOC'] = SOC_series
            df['E_carica_PV'] = E_carica_PV_list
            df['E_carica_rete'] = E_carica_rete_list
            df['E_scarica'] = E_scarica_list
            df['Immissione'] = Immissione_list
            df['Prelievo_rete'] = Prelievo_list
            df['E_carica'] = df['E_carica_PV'] + df['E_carica_rete']

            df['Costo_baseline'] = df['Carico_energia'] * df['prezzo']
            df['Costo_prelievo'] = df['Prelievo_rete'] * df['prezzo']
            df['Ricavi_Immissione'] = df['Immissione'] * df['Prezzo_vendita']
            df['Costo_finale'] = df['Costo_prelievo'] - df['Ricavi_Immissione']

            # --- Energia e risparmio da spostamento ---
            df['Risparmio_spostamento_orario'] = risparmio_spostamento_series
            df['Risparmio_carica_PV_orario'] = risparmio_carica_PV_series
            df['Risparmio_PV_usato_orario'] = risparmio_PV_usato_series

            risparmio_shift = df['Risparmio_spostamento_orario'].sum()
            risparmio_carica_PV = df['Risparmio_carica_PV_orario'].sum()
            risparmio_PV_usato = df['Risparmio_PV_usato_orario'].sum()

            # --- Risultati annuali ---
            costo_baseline = df['Costo_baseline'].sum()
            costo_prelievo = df['Costo_prelievo'].sum()
            ricavi_immissione = df['Ricavi_Immissione'].sum()
            costo_finale = df['Costo_finale'].sum()
            risparmio = costo_baseline - costo_finale

            # --- CAPEX ---
            CAPEX_PV = pv_param['pv_size'] * pv_param['costo_unitario_kW']
            CAPEX_batt = E_nom_kWh * batt_param['costo_unitario_kWh']
            CAPEX_totale = CAPEX_PV + CAPEX_batt

            # --- OPEX annui ---
            OPEX_PV = CAPEX_PV * pv_param['perc_manutenzione']
            OPEX_batt = CAPEX_batt * batt_param['perc_manutenzione']
            OPEX_totale = OPEX_PV + OPEX_batt

            orizzonte_anni = sim_param['orizzonte_anni']

            # Frazione di degrado per ciclo full-equivalent
            degrad_per_cycle = (1.0 - batt_param['C_EoL']) / batt_param['N_cicli_EoL']

            # Liste per salvare risultati annuali
            C_res_list = []
            risparmio_annuo_list = []

            for anno in range(1, orizzonte_anni + 1):
                # Copia del dataframe per l'anno corrente
                df_anno = df.copy()

                # --- Normalizza SOC ---
                df_anno['SOC_norm'] = df_anno['SOC'] / E_nom_kWh

                # --- Calcolo cicli equivalenti annuali ---
                soc_series = df_anno['SOC_norm'].to_numpy()
                deltas = np.abs(np.diff(soc_series))
                EFC_annual = np.sum(deltas) / 2.0

                # --- Capacità residua cumulativa fino all'anno corrente ---
                EFC_cum = EFC_annual * anno
                C_res_annual = max(batt_param['C_EoL'], 1.0 - EFC_cum * degrad_per_cycle)
                C_res_list.append(C_res_annual)

                # --- Riduzione risparmio annuo proporzionale alla capacità residua ---
                risparmio_annuo_base = risparmio
                risparmio_annuo_degrad = risparmio_annuo_base * C_res_annual
                risparmio_annuo_list.append(risparmio_annuo_degrad)

            # --- Risultati cumulativi ---
            C_res_finale = C_res_list[-1]
            risparmio_totale_25anni = sum(risparmio_annuo_list)

            # --- Flussi di cassa per IRR ---
            flussi_cassa = [-CAPEX_totale] + [r - OPEX_totale for r in risparmio_annuo_list]
            IRR_percent = npf.irr(flussi_cassa) * 100

            # --- Payback cumulato  ---
            cumulato = -CAPEX_totale
            payback = None
            for i, r in enumerate(risparmio_annuo_list):
                cumulato += r - OPEX_totale
                if payback is None and cumulato >= 0:
                    payback = i + 1  # anno in cui cumulato >= 0

            # --- ROI annuo medio ---
            ROI_percent = np.mean([(r - OPEX_totale) / CAPEX_totale * 100 for r in risparmio_annuo_list])

            # --- Risultati ---
            print(f"IRR: {IRR_percent:.2f}%")
            print(f"Payback (cumulato): {payback} anni")
            print(f"ROI annuo medio: {ROI_percent:.2f}%")
            risultati.append({
                "Numero campi PV": pv_modules,
                "Picco coperto [%]": picco_coperto_percentuale,
                "Numero moduli batterie": n_BESS,
                "Capacità batteria [kWh]": E_nom_kWh,
                "Costo Annuale baseline [€]": round(costo_baseline, 2),
                "Risparmio annuo [€]": round(risparmio, 2),
                "Risparmio shift [€]": round(risparmio_shift, 2),
                "Risparmio carica PV [€]": round(risparmio_carica_PV, 2),
                "Risparmio PV autoconsumo [€]": round(risparmio_PV_usato, 2),
                "Ricavi PV immissione[€]": round(ricavi_immissione, 2),
                "CAPEX [€]": round(CAPEX_totale, 2),
                "CAPEX batteria [€]": round(CAPEX_batt, 2),
                "CAPEX PV [€]": round(CAPEX_PV, 2),
                "OPEX [€]": round(OPEX_totale, 2),
                "OPEX batteria [€]": round(OPEX_batt, 2),
                "OPEX PV [€]": round(OPEX_PV, 2),
                "ROI annuo medio [%]": round(ROI_percent, 2),
                "IRR [%]": round(IRR_percent, 2),
                "Payback period [anni]": payback,
                "Capacità residua finale": round(C_res_finale, 2)

            })
df_risultati = pd.DataFrame(risultati)
df_risultati.to_csv(f"risultati.csv", index=False)

# todo: aggiungi una logica che restituisca l'ottima size!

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
             label=f"{int(picco * 100)}%")
plt.xlabel("Numero di Batterie", fontsize=12)
plt.ylabel("Risparmio Costo Annuale (k€)", fontsize=12)
plt.title("Risparmio Annuale vs Numero di Batterie", fontsize=14)
plt.xticks(n_bess_list)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Picco coperto", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(f"immagini_presentazione/risparmio_vs_BESS_{pv_modules}_2.png")
plt.show()

# --- 2. Risparmio vs Soglia per diversi n_BESS ---
plt.figure(figsize=(10, 6))
for i, n_bess in enumerate(n_bess_list):
    subset = df_risultati[df_risultati["Numero moduli batterie"] == n_bess]
    plt.plot(subset["Picco coperto [%]"] * 100, subset["Risparmio annuo [€]"] / 1000,
             marker=markers[i % len(markers)], linestyle='-', linewidth=2,
             label=f"{n_bess} ")
plt.xlabel("Picco coperto (%)", fontsize=12)
plt.ylabel("Risparmio Costo Annuale (k€)", fontsize=12)
plt.title("Risparmio Annuale vs Soglia per diverse taglie di batteria", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Numero BESS", fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig(f"immagini_presentazione/risparmio_vs_soglia_{pv_modules}_2.png")
plt.show()

df['AnnoMese'] = df['Time'].dt.to_period('M')

colors_map = {1: 'tomato', 2: 'gold', 3: 'skyblue'}
legend_elements = [
    Line2D([0], [0], color=colors_map[i], lw=2, label=f'Carico Fascia {i}')
    for i in [1, 2, 3]
]

E_bess_max = E_nom_kWh

for periodo, gruppo in df.groupby('AnnoMese'):
    df_plot = gruppo.sort_values('Time').set_index('Time')

    x = mdates.date2num(df_plot.index.to_pydatetime())
    y = df_plot['Carico_energia'].values
    fascia = df_plot['fascia'].values

    # Segmenti colorati per fascia
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    segment_colors = [colors_map[f] for f in fascia[:-1]]

    fig, (ax, ax2) = plt.subplots(nrows=2, figsize=(15, 10), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1]})

    # --- Carico netto al netto del PV ---
    # df_plot['Carico_netto_PV'] = df_plot['Carico_energia']
    # if 'PV_aggr' in df_plot.columns:
    #    df_plot['Carico_netto_PV'] -= df_plot['PV_aggr']
    # ax.plot(df_plot.index, df_plot['Carico_netto_PV'],
    #        color='green', linewidth=2, label='Carico')

    # --- Carico finale con batteria ---
    # if 'E_scarica' in df_plot.columns and 'E_carica' in df_plot.columns:
    #   df_plot['Carico_finale'] = (
    #          df_plot['Carico_netto_PV'] - df_plot['E_scarica'] + df_plot['E_carica']
    # )
    # ax.plot(df_plot.index, df_plot['Carico_finale'],
    #       color='green', linewidth=2, label='Carico + PV + BESS')

    # --- Curva Prelievo ---
    if 'Prelievo_rete' in df_plot.columns:
        ax.plot(df_plot.index, df_plot['Prelievo_rete'], color='green', linestyle='-', linewidth=2,
                label='Prelievo da rete')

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
                label='Immissione')

    # --- Soglia giornaliera ---
    if 'Soglia_picco' in df_plot.columns:
        ax.plot(df_plot.index, df_plot['Soglia_picco'],
                color='orange', linestyle='-.', label='Soglia giornaliera')
        soglia = df_plot['Soglia_picco'].values
    else:
        soglia = np.zeros(len(df_plot))

    # --- Energia scaricata/caricata ---
    if 'E_scarica' in df_plot.columns:
        ax.fill_between(df_plot.index, soglia, soglia + df_plot['E_scarica'],
                        color='red', alpha=0.3, label='Energia scaricata BESS')
    if 'E_carica' in df_plot.columns:
        ax.fill_between(df_plot.index, soglia, soglia - df_plot['E_carica'],
                        color='green', alpha=0.3, label='Energia caricata BESS')

    # --- Asse principale ---
    ax.set_xlim(df_plot.index.min(), df_plot.index.max())
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.set_ylabel("Energia [kWh]")
    ax.set_title(f"Andamento carico - {n_BESS} moduli - picco coperto {picco_coperto_percentuale * 100} % - {periodo}")

    # --- Legenda corretta ---
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        legend_elements + handles,
        [h.get_label() for h in legend_elements] + labels,
        fontsize=12
    )

    # SUBPLOT del SOC%
    if 'SOC' in df_plot.columns:
        df_plot['SOC_%'] = (df_plot['SOC'] / E_bess_max) * 100
        ax2.plot(df_plot.index, df_plot['SOC_%'],
                 color='purple', linewidth=2, label='SoC [%]')
        ax2.set_ylabel("SoC [%]")
        ax2.set_ylim(0, 100)
        ax2.legend(fontsize=12, loc='upper right')

    # --- X shared ---
    fig.autofmt_xdate()
    ax2.set_xlabel("Tempo 15'")

    plt.tight_layout()
    plt.show()

# todo: aggiungi grafico dei blocchi e distribuzioni per vedere come cambia
