import matplotlib.pyplot as plt
from glob import glob
import os
import pandas as pd

### --- PV DATI --- ### 2013-2023
# Cartella contenente tutti i file Excel
folder_path = 'data/Synaptiq'

# Trova tutti i file Excel che corrispondono al pattern
excel_files = glob(os.path.join(folder_path, '*.xlsx'))  # o '*.xls' se estensione diversa

# Lista per tenere tutti i DataFrame
dfs = []

for file in excel_files:
    # Legge il foglio (se hai più fogli, specifica sheet_name)
    df = pd.read_excel(file)
    # Aggiunge una colonna con l'anno se vuoi
    # df['Year'] = os.path.basename(file).split()[0]
    dfs.append(df)

# Unisce tutti i DataFrame
combined_df = pd.concat(dfs, ignore_index=True)
combined_df = combined_df.fillna(0)
combined_df["PV_1"] = combined_df["SolarLab2 Sezione1 - Energy"]
combined_df["PV_1"] = combined_df["PV_1"].clip(upper=39.95 * 0.25)
combined_df["PV_2"] = combined_df["SolarLab2 Sezione2 - Energy"]
combined_df["PV_2"] = combined_df["PV_2"].clip(upper=199.5 * 0.25)
combined_df["PV_3"] = combined_df["SolarLab2 Sezione3 - Energy"]
combined_df["PV_3"] = combined_df["PV_3"].clip(upper=987.945 * 0.25)
combined_df["PV_4"] = combined_df["SolarLab2 Sezione4 - Energy"]
combined_df["PV_4"] = combined_df["PV_4"].clip(upper=1237.035 * 0.25)
combined_df["PV_aggr"] = combined_df["PV_1"] + combined_df["PV_1"] + combined_df["PV_2"] + combined_df["PV_3"] + \
                         combined_df["PV_4"]
combined_df['Time'] = combined_df['Time'].str.replace('T', ' ')
df_pv_2023 = combined_df[['Time', 'PV_aggr']]

### --- PV DATI --- ### 2024-2025
df_pv_20245 = pd.read_csv('data/produzione_pv.csv')
combined_df = combined_df.fillna(0)
df_pv_20245["PV_1"] = df_pv_20245["SolarLab2Sezione1"]
df_pv_20245["PV_1"] = df_pv_20245["PV_1"].clip(upper=39.95 * 0.25)
df_pv_20245["PV_2"] = df_pv_20245["SolarLab2Sezione2"]
df_pv_20245["PV_2"] = df_pv_20245["PV_2"].clip(upper=199.5 * 0.25)
df_pv_20245["PV_3"] = df_pv_20245["SolarLab2Sezione3"]
df_pv_20245["PV_3"] = df_pv_20245["PV_3"].clip(upper=987.945 * 0.25)
df_pv_20245["PV_4"] = df_pv_20245["SolarLab2Sezione4"]
df_pv_20245["PV_4"] = df_pv_20245["PV_4"].clip(upper=199.5 * 0.25)
df_pv_20245["PV_aggr"] = df_pv_20245["PV_1"] + df_pv_20245["PV_1"] + df_pv_20245["PV_2"] + df_pv_20245["PV_3"] + \
                         df_pv_20245["PV_4"]
df_pv_20245 = df_pv_20245[['Time', 'PV_aggr']]

df_pv = pd.concat([df_pv_2023, df_pv_20245])
df_pv["Time"] = pd.to_datetime(
    df_pv["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

df_pv.to_csv('data/04-12.csv')

df_pv_irr2023 = pd.read_csv('data/Irr horizontale 2013-2023.csv', sep=';')

df_pv_irr20245 = pd.read_csv('data/SolarLab2 - Irr orizonatale da synaptiq genn24-magg25.csv', sep=';')
df_pv_irr = pd.concat([df_pv_irr2023, df_pv_irr20245])
df_pv_irr["Time"] = pd.to_datetime(
    df_pv_irr["Time"].astype(str).str.strip(),
    format="%Y-%m-%dT%H:%M:%S", )
df_pv_irr = df_pv_irr.fillna(0)
df_pv_irr = df_pv_irr.rename(columns={"SolarLab2 Sezione1 - Irradiation Horizontal": "Irr"})
df_pv_irr = df_pv_irr.drop(columns="SolarLab2 Sezione1 - Irradiation Horizontal (Satellite) [Obsolete]")

df_pv = pd.merge(df_pv, df_pv_irr, on='Time', how='left')

df_pv.to_csv('data/pv_04-12.csv')

df = pd.read_csv('data/dati_input/load2013.csv', sep=';')

df['power'] = df['power'].str.replace(',', '.').astype(float)


# Drop duplicates keeping the non-zero one
def keep_nonzero(group):
    # If only one row, return it
    if len(group) == 1:
        return group
    # Prefer rows where power != 0
    non_zero = group[group['power'] != 0]
    if not non_zero.empty:
        return non_zero.iloc[[0]]  # keep the first non-zero
    else:
        return group.iloc[[0]]  # both zero, keep one


# Apply the rule to duplicates
df_cleaned = df.groupby(['Time', 'flow'], group_keys=False).apply(keep_nonzero).reset_index(drop=True)
df_cleaned['Time'] = pd.to_datetime(df_cleaned['Time'], dayfirst=True)

# Now sort by Time
df_cleaned = df_cleaned.sort_values('Time').reset_index(drop=True)
# Now pivot safely
df_pivot = df_cleaned.pivot(index='Time', columns='flow', values='power').reset_index()

# Rename columns as requested
df_pivot = df_pivot.rename(columns={'A1': 'Prelievo', 'A2': 'Immissione'})

# Ensure Time is parsed as datetime
df_pivot['Time'] = pd.to_datetime(df_pivot['Time'], format='%d/%m/%Y %H:%M')
df_pivot = df_pivot.drop(columns="R1")

n = 600  # ad esempio le prime 100 righe

# Filtro le prime n righe
df_plot = df_pivot.head(n)
# Plot

plt.figure(figsize=(12, 6))
plt.plot(df_plot['Time'], df_plot['Prelievo'], label='Prelievo', color='blue')
plt.plot(df_plot['Time'], df_plot['Immissione'], label='Immissione', color='orange')
plt.xlabel('Time')
plt.ylabel('Power')
plt.title('Prelievo e Immissione (prime {} righe)'.format(n))
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print('oooo')

folder_path = "Prelievo-Immissione 2024"
data_prelievo = []
data_immissione = []

for file in sorted(os.listdir(folder_path)):
    file_path = os.path.join(folder_path, file)
    print(f"Processing {file}...")

    # Determina tipo file
    if "prelievo" in file.lower():
        tipo = "Prelievo"
    elif "immissione" in file.lower() or "immisione" in file.lower():
        tipo = "Immissione"
    else:
        print(f"File ignorato: {file}")
        continue

    df = pd.read_csv(
        file_path,
        sep=';',
        header=0,
        decimal=',',
        index_col=False,
        engine='python'
    )

    # Prima colonna = data
    date_col = df.columns[0]

    # Trasforma in formato lungo (melt)
    df_long = df.melt(id_vars=[date_col], var_name='Time_of_day', value_name=tipo)
    df_long['Time_of_day'] = df_long['Time_of_day'].str[:-6]
    # Crea colonna datetime
    df_long['Datetime'] = pd.to_datetime(
        df_long[date_col].astype(str).str.strip() + ' ' + df_long['Time_of_day'].astype(str).str.strip(),
        dayfirst=True,
        errors='coerce'
    )

    # Tieni solo colonne utili e converti in numerico
    df_long = df_long[['Datetime', tipo]].dropna(subset=['Datetime'])
    df_long[tipo] = pd.to_numeric(df_long[tipo], errors='coerce')

    # Aggiungi alla lista corretta
    if tipo == "Prelievo":
        data_prelievo.append(df_long)
    else:
        data_immissione.append(df_long)

# === CONCATENA TUTTI I FILE ===
prelievo_all = pd.concat(data_prelievo, ignore_index=True)
immissione_all = pd.concat(data_immissione, ignore_index=True)


# === GESTIONE DUPLICATI (mantieni solo valori != 0) ===
def gestisci_duplicati(df, col_name):
    # Ordina per Datetime e poi col_name, mettendo i valori != 0 prima
    df_sorted = df.sort_values(["Datetime", col_name], ascending=[True, False])
    # Se dupli timestamp identico (orario), tieni solo il primo (cioè non-zero se presente)
    df_nodup = df_sorted.drop_duplicates(subset=["Datetime"], keep="first")
    return df_nodup.sort_values("Datetime").reset_index(drop=True)


prelievo_all = gestisci_duplicati(prelievo_all, "Prelievo")
immissione_all = gestisci_duplicati(immissione_all, "Immissione")

# === MERGE ===
df_final = pd.merge(prelievo_all, immissione_all, on="Datetime", how="outer")

# Riempie eventuali NaN con 0
df_final_2024 = df_final.fillna(0).sort_values("Datetime").reset_index(drop=True)
df_final_2024 = df_final_2024.rename(columns={"Datetime": "Time"})

df_load = pd.concat([df_pivot, df_final_2024])
# Salva CSV finale
output_path = "data/load_04_12.csv"
os.makedirs("data", exist_ok=True)
df_load.to_csv(output_path, index=False, sep=',', decimal='.')
