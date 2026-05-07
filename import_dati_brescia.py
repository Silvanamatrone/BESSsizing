import pandas as pd
import glob
import os

# percorso della cartella con i file excel (adatta al tuo caso)
cartella = "data/Curve_di_carico_Brescia"

# prendi tutti i file Excel nella cartella
files = glob.glob(os.path.join(cartella, "*.xlsx*"))

# lista per salvare i dataframe mensili
df_list = []

for file in files:
    # leggi il file (se il foglio si chiama sempre uguale puoi specificarlo con sheet_name="Foglio1")
    df_mese = pd.read_excel(file)

    # assicurati che ci sia una colonna con data/ora
    # se serve, convertila in datetime
    df_mese['Time'] = pd.to_datetime(df_mese['Data ora'], format='%d/%m/%Y %H.%M.%S')

    df_list.append(df_mese)

# concatena tutti i DataFrame
df_anno = pd.concat(df_list)

# ordina per data/ora
df_anno = df_anno.sort_values(by="Time").reset_index(drop=True)
df_anno['Carico_energia'] = df_anno['Valore di energia attiva']
df = df_anno[['Time', 'Carico_energia']]

df.to_csv("data/dati_Brescia.csv", index=False)
