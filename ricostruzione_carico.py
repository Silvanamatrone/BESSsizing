import pandas as pd
import matplotlib.pyplot as plt

df_pv = pd.read_csv('data/pv_04-12.csv')

df_pv['Time'] = pd.to_datetime(df_pv['Time'], format='%Y-%m-%d %H:%M:%S')

periods_to_remove = [
    (pd.Timestamp('2013-10-12'), pd.Timestamp('2013-10-20')),
    (pd.Timestamp('2014-03-04'), pd.Timestamp('2014-03-23')),
    (pd.Timestamp('2014-05-02'), pd.Timestamp('2014-05-08')),
    (pd.Timestamp('2016-09-23'), pd.Timestamp('2016-09-25')),
    (pd.Timestamp('2018-07-01'), pd.Timestamp('2018-08-15')),
    (pd.Timestamp('2019-08-10'), pd.Timestamp('2019-08-20')),
    (pd.Timestamp('2020-03-12'), pd.Timestamp('2020-05-11')),
    (pd.Timestamp('2020-11-06'), pd.Timestamp('2020-11-10')),
    (pd.Timestamp('2021-09-01'), pd.Timestamp('2021-10-18')),
    (pd.Timestamp('2023-09-26'), pd.Timestamp('2023-12-11')),

]
mask = False
for (s, e) in periods_to_remove:
    mask |= (df_pv['Time'] >= s) & (df_pv['Time'] <= e)
df_cleaned_pv = df_pv[~mask].reset_index(drop=True)

df_cleaned_pv['Year'] = df_cleaned_pv['Time'].dt.year

for year, group in df_pv.groupby('Year'):
    plt.figure(figsize=(12, 6))
    plt.plot(group['Time'], group['PV_aggr'], label=str(year), color='orange')
    plt.plot(group['Time'], group['Irr'], label=str(year), color='blue')

    plt.xlabel('Time')
    plt.legend()
    plt.show()


# carica dati prelievo e immissione datetime (kWh)
df_prelievo = pd.read_csv('prelievo_immissione.csv')

df_prelievo["Time"] = pd.to_datetime(
    df_prelievo["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

# carica dati prelievo e immissione datetime (kWh)
df_carico = pd.read_csv('data/dati_input/dataset_carico.csv')
df_carico["Time"] = pd.to_datetime(
    df_carico["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )
df_carico['PV_aggr'] = df_pv['PV_aggr']

# carica dati prelievo e immissione datetime (kWh)
df_2025 = pd.read_csv('data/energy_all_years.csv', sep=';', decimal=',')
df_2025["Time"] = pd.to_datetime(
    df_2025["Time"].astype(str).str.strip(),
    format="%Y-%m-%d %H:%M:%S", )

df_prelievo['PV_aggr'] = df_pv['PV_aggr']
df_prelievo['Carico_energia'] = df_prelievo['Prelievo'] + df_prelievo['PV_aggr'] * 0.95 * 0.96 - df_prelievo[
    'Immissione']
df_prelievo['Carico_energia'] = df_prelievo['Carico_energia'].clip(lower=0)
df_prelievo = df_prelievo[['Time', 'PV_aggr', 'Carico_energia']]
df_combined = pd.concat([df_prelievo, df_carico], ignore_index=True)

df_2025 = pd.merge(df_2025, df_pv, on='Time')
df_2025['Carico_energia'] = df_2025['Prelievo'] + df_2025['PV_aggr'] * 0.95 * 0.96 - df_2025['Immissione']
df_2025['Carico_energia'] = df_2025['Carico_energia'].clip(lower=0)
df_2025 = df_2025[['Time', 'PV_aggr', 'Carico_energia']]
df_combined_2 = pd.concat([df_combined, df_2025], ignore_index=True)
# df_combined_2["Carico_energia"] = df_combined_2["Carico_energia"].clip(upper=600)


df = df_combined_2[(df_combined_2['Time'] >= '2013-03-01')]

periods_to_remove = [
    (pd.Timestamp('2013-10-12'), pd.Timestamp('2013-10-20')),
    (pd.Timestamp('2014-03-04'), pd.Timestamp('2014-03-23')),
    (pd.Timestamp('2014-05-02'), pd.Timestamp('2014-05-08')),
    (pd.Timestamp('2016-09-23'), pd.Timestamp('2016-09-25')),
    (pd.Timestamp('2018-07-01'), pd.Timestamp('2018-08-15')),
    (pd.Timestamp('2019-08-10'), pd.Timestamp('2019-08-20')),
    (pd.Timestamp('2020-03-12'), pd.Timestamp('2020-05-11')),
    (pd.Timestamp('2020-11-06'), pd.Timestamp('2020-11-10')),
    (pd.Timestamp('2021-09-01'), pd.Timestamp('2021-10-18')),
    (pd.Timestamp('2023-09-26'), pd.Timestamp('2023-12-11')),
    (pd.Timestamp('2024-10-27'), pd.Timestamp('2024-10-28')),

]
mask = False
for (s, e) in periods_to_remove:
    mask |= (df['Time'] >= s) & (df['Time'] <= e)
df_cleaned = df[~mask].reset_index(drop=True)
df_cleaned.to_csv('dataset_carico_storico.csv', index=False)


df_cleaned['Year'] = df_cleaned['Time'].dt.year

for year, group in df_cleaned.groupby('Year'):
    plt.figure(figsize=(12, 6))
    plt.plot(group['Time'], group['Carico_energia'], label=str(year), color='blue')
    # plt.plot(group['Time'], group['Immissione'], label=str(year)+str('imm'), color='green')
    # plt.plot(group['Time'], group['PV_aggr'], label=str(year), color='orange')

    plt.xlabel('Time')
    plt.ylabel('Carico Energia')
    plt.title('Carico Energia per anno')
    plt.legend()
    plt.show()


