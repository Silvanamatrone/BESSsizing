import pandas as pd


df = pd.read_csv('data/dati_input/dmpc/results_dmpc.csv')

dates = pd.date_range(start="2018-03-02 00:00",
                      periods=56901,
                      freq="15T")
df['Time'] = dates


italian_holidays = pd.to_datetime([
    # 2018
    "2018-01-01","2018-01-06","2018-04-01","2018-04-02","2018-04-25",
    "2018-05-01","2018-06-02","2018-08-15","2018-11-01","2018-12-08",
    "2018-12-25","2018-12-26",
    # 2019
    "2019-01-01","2019-01-06","2019-04-21","2019-04-22","2019-04-25",
    "2019-05-01","2019-06-02","2019-08-15","2019-11-01","2019-12-08",
    "2019-12-25","2019-12-26"
])

# ======================
# 3. FUNZIONE FASCIA
# ======================
def get_fascia(ts):
    # Festività → F3
    if ts.normalize() in italian_holidays:
        return 3

    weekday = ts.weekday()  # 0=lun, 6=dom
    hour = ts.hour

    # Domenica
    if weekday == 6:
        return 3

    # Sabato
    if weekday == 5:
        if 7 <= hour < 23:
            return 2
        else:
            return 3

    # Lun–Ven
    if 0 <= weekday <= 4:
        if 8 <= hour < 19:
            return 1
        elif (7 <= hour < 8) or (19 <= hour < 23):
            return 2
        else:
            return 3

    return 3

# ======================
# 4. APPLICA
# ======================
df["fascia"] = df["Time"].apply(get_fascia)

# ======================
# 5. SALVA CSV
# ======================
#df.to_csv("dataset_prezzi.csv", index=False)

df = pd.read_csv("data/dati_input/tesi/dati_prezzi.csv")

# Mappa mesi italiano -> inglese
mesi_map = {
    'gen': 'Jan', 'feb': 'Feb', 'mar': 'Mar', 'apr': 'Apr',
    'mag': 'May', 'giu': 'Jun', 'lug': 'Jul', 'ago': 'Aug',
    'set': 'Sep', 'ott': 'Oct', 'nov': 'Nov', 'dic': 'Dec'
}

# Sostituisci mesi italiani con inglesi
df['Time'] = df['Time'].str.lower().str.replace(
    r'([a-z]{3})',
    lambda x: mesi_map[x.group()],
    regex=True
)

# Ora funziona
df['Time'] = pd.to_datetime(df['Time'], format="%b-%y")


# ======================
# 2. FUNZIONE FASCIA
# ======================
def get_fascia(ts):
    weekday = ts.weekday()
    hour = ts.hour

    # Domenica
    if weekday == 6:
        return 3

    # Sabato
    if weekday == 5:
        return 2 if 7 <= hour < 23 else 3

    # Lun–Ven
    if weekday <= 4:
        if 8 <= hour < 19:
            return 1
        elif (7 <= hour < 8) or (19 <= hour < 23):
            return 2
        else:
            return 3

    return 3

# ======================
# 3. ESPANSIONE MESE → 15 MIN
# ======================
all_data = []

for _, row in df.iterrows():
    start = row["Time"]
    end = start + pd.offsets.MonthEnd(0)

    timestamps = pd.date_range(start=start, end=end + pd.Timedelta(days=1) - pd.Timedelta(minutes=15), freq="15min")

    temp_df = pd.DataFrame({"Time": timestamps})

    # Calcola fascia
    temp_df["fascia"] = temp_df["Time"].apply(get_fascia)

    # Prezzo acquisto (dipende da fascia)
    temp_df["prezzo_acquisto"] = temp_df["fascia"].map({
        1: row["F1"],
        2: row["F2"],
        3: row["F3"]
    })

    # Prezzo vendita (costante nel mese)
    temp_df["prezzo_vendita"] = row["prezzo"]  # oppure il nome della tua colonna

    all_data.append(temp_df)

# ======================
# 4. CONCATENA
# ======================
df_final = pd.concat(all_data, ignore_index=True)





# ======================
# 1. CREA TIMESTAMP
# ======================
df = pd.DataFrame({
    "Time": pd.date_range(
        start="2018-03-01",
        end="2019-10-31 23:45:00",
        freq="15min"
    )
})

# ======================
# 2. FESTIVITÀ ITALIANE
# ======================
italian_holidays = pd.to_datetime([
    # 2018
    "2018-01-01","2018-01-06","2018-04-01","2018-04-02","2018-04-25",
    "2018-05-01","2018-06-02","2018-08-15","2018-11-01","2018-12-08",
    "2018-12-25","2018-12-26",
    # 2019
    "2019-01-01","2019-01-06","2019-04-21","2019-04-22","2019-04-25",
    "2019-05-01","2019-06-02","2019-08-15","2019-11-01","2019-12-08",
    "2019-12-25","2019-12-26"
])

# ======================
# 3. FUNZIONE FASCIA
# ======================
def get_fascia(ts):
    # Festività → F3
    if ts.normalize() in italian_holidays:
        return 3

    weekday = ts.weekday()  # 0=lun, 6=dom
    hour = ts.hour

    # Domenica
    if weekday == 6:
        return 3

    # Sabato
    if weekday == 5:
        if 7 <= hour < 23:
            return 2
        else:
            return 3

    # Lun–Ven
    if 0 <= weekday <= 4:
        if 8 <= hour < 19:
            return 1
        elif (7 <= hour < 8) or (19 <= hour < 23):
            return 2
        else:
            return 3

    return 3

# ======================
# 4. APPLICA
# ======================
df["fascia"] = df["Time"].apply(get_fascia)

# ======================
# 5. SALVA CSV
# ======================
#df.to_csv("dataset_prezzi.csv", index=False)


df = pd.read_csv("data/dati_input/tesi/dati_prezzi.csv")

# Mappa mesi italiano -> inglese
mesi_map = {
    'gen': 'Jan', 'feb': 'Feb', 'mar': 'Mar', 'apr': 'Apr',
    'mag': 'May', 'giu': 'Jun', 'lug': 'Jul', 'ago': 'Aug',
    'set': 'Sep', 'ott': 'Oct', 'nov': 'Nov', 'dic': 'Dec'
}

# Sostituisci mesi italiani con inglesi
df['Time'] = df['Time'].str.lower().str.replace(
    r'([a-z]{3})',
    lambda x: mesi_map[x.group()],
    regex=True
)

# Ora funziona
df['Time'] = pd.to_datetime(df['Time'], format="%b-%y")


# ======================
# 2. FUNZIONE FASCIA
# ======================
def get_fascia(ts):
    weekday = ts.weekday()
    hour = ts.hour

    # Domenica
    if weekday == 6:
        return 3

    # Sabato
    if weekday == 5:
        return 2 if 7 <= hour < 23 else 3

    # Lun–Ven
    if weekday <= 4:
        if 8 <= hour < 19:
            return 1
        elif (7 <= hour < 8) or (19 <= hour < 23):
            return 2
        else:
            return 3

    return 3

# ======================
# 3. ESPANSIONE MESE → 15 MIN
# ======================
all_data = []

for _, row in df.iterrows():
    start = row["Time"]
    end = start + pd.offsets.MonthEnd(0)

    timestamps = pd.date_range(start=start, end=end + pd.Timedelta(days=1) - pd.Timedelta(minutes=15), freq="15min")

    temp_df = pd.DataFrame({"Time": timestamps})

    # Calcola fascia
    temp_df["fascia"] = temp_df["Time"].apply(get_fascia)

    # Prezzo acquisto (dipende da fascia)
    temp_df["prezzo_acquisto"] = temp_df["fascia"].map({
        1: row["F1"],
        2: row["F2"],
        3: row["F3"]
    })

    # Prezzo vendita (costante nel mese)
    temp_df["prezzo_vendita"] = row["prezzo"]  # oppure il nome della tua colonna

    all_data.append(temp_df)

# ======================
# 4. CONCATENA
# ======================
df_final = pd.concat(all_data, ignore_index=True)

# ======================
# 5. SALVA
# ======================
df_final.to_csv("dataset_prezzi.csv", index=False)

print("✅ Dataset creato:", df_final.shape)
print(df_final.head())









'''

df = pd.read_csv('data/dati_input/tesi/dataset.csv')
def parse_mixed_date(x):
    try:
        return pd.to_datetime(x, format='%d-%b-%Y %H:%M:%S')
    except:
        try:
            return pd.to_datetime(x, format='%d/%m/%Y %H:%M')
        except:
            return pd.NaT

df['Time'] = df['Time'].apply(parse_mixed_date)
df.to_csv('dataset_carico.csv',index=False)
print('SS')'''