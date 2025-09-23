import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('risultati.csv', delimiter=',')  # Modifica il percorso se serve

# Calcola il Risparmio Netto
df['Risparmio Netto [€]'] = df['Risparmio annuo [€]'] - df['OPEX batteria [€]']

# Ordina i dati per Picco coperto e Numero moduli
df.sort_values(['Picco coperto [%]', 'Numero moduli batterie'], inplace=True)

# Calcola l'incremento marginale del Risparmio Netto
df['Delta Risparmio Netto [€]'] = df.groupby('Picco coperto [%]')['Risparmio Netto [€]'].diff()

# Trova il numero di moduli ottimale per ciascun Picco coperto
optimal_modules = []

for picco, group in df.groupby('Picco coperto [%]'):
    # Condizione: incrementi marginali positivi e ROI decrescente ma > 0
    optimal = group.loc[group['Delta Risparmio Netto [€]'] < 0, 'Numero moduli batterie'].min()
    if pd.isna(optimal):  # Se non trovi un punto negativo, prendi l'ultimo modulo
        optimal = group['Numero moduli batterie'].max()
    optimal_modules.append({'Picco coperto [%]': picco, 'Modulo ottimale': optimal})

optimal_df = pd.DataFrame(optimal_modules)
optimal_df.to_csv(f"calcolo.csv", index=False)

print("Modulo ottimale per ogni Picco coperto [%]:")
print(optimal_df)

