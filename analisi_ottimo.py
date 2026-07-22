import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# CARICAMENTO DATI
# ==========================================================
df = pd.read_csv("risultati_tesi_Scenario_4_PV_[1, 2]_0_fasce.csv")

lamb = 0.5


df['parametro'] = df['LCOS'] + lamb * (df['SOC based utilization']-0.7)**2
# Colonne utilizzate
cov_col = "Copertura picchi [%]"  # da massimizzare
util_col = "Risparmio annuo [€]"  # da massimizzare
viol_col = "SOC based utilization"  # da minimizzare


# ==========================================================
# CALCOLO FRONTIERA DI PARETO
# ==========================================================

def is_dominated(i, data):
    """
    Restituisce True se la soluzione i è dominata da almeno
    un'altra soluzione.
    """
    for j in range(len(data)):
        if i == j:
            continue

        better_or_equal = (
                data.loc[j, cov_col] >= data.loc[i, cov_col] and
                data.loc[j, util_col] >= data.loc[i, util_col] and
                data.loc[j, viol_col] <= data.loc[i, viol_col]
        )

        strictly_better = (
                data.loc[j, cov_col] > data.loc[i, cov_col] or
                data.loc[j, util_col] > data.loc[i, util_col] or
                data.loc[j, viol_col] < data.loc[i, viol_col]
        )

        if better_or_equal and strictly_better:
            return True

    return False


pareto_mask = [not is_dominated(i, df) for i in range(len(df))]
pareto_df = df[pareto_mask].copy()

# Ordinamento per leggibilità
pareto_df = pareto_df.sort_values(
    by="Copertura picchi [%]",
    ascending=False
)
pareto_df.to_csv('pareto.csv')
print("\n=== SOLUZIONI PARETO-OTTIMALI ===\n")
print(
    pareto_df[
        [
            "Picco coperto [%]",
            "Numero moduli batterie",
            "Capacità batteria [kWh]",
            "Copertura picchi [%]",
            "Utilization batteria [%]",
            "Violazioni picco [%]"
        ]
    ]
)

# ==========================================================
# PLOT 3D DELLA FRONTIERA
# ==========================================================

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Tutte le soluzioni
ax.scatter(
    df[viol_col],
    df[util_col],
    df[cov_col],
    alpha=0.4,
    label="Solutions"
)

# Soluzioni Pareto
ax.scatter(
    pareto_df[viol_col],
    pareto_df[util_col],
    pareto_df[cov_col],
    s=120,
    label="Pareto",
)
ax.legend(prop={"size": 20})

# Etichette Pareto
for _, row in pareto_df.iterrows():
    label = f"B{int(row['Numero moduli batterie'])}-PV{int(row['Picco coperto [%]'])}"

    ax.text(
        row[viol_col],
        row[util_col],
        row[cov_col],
        label,
        fontsize=8
    )

ax.set_xlabel("phi ↓",fontsize=20)
ax.set_ylabel("Savings [euro] ↑",fontsize=20)
ax.set_zlabel("Peak coverage [%] ↑",fontsize=20)
ax.legend()

plt.tight_layout()
plt.show()

# ==========================================================
# PLOT 2D (più leggibile)
# ==========================================================

plt.figure(figsize=(10, 7))

plt.scatter(
    df[viol_col],
    df[cov_col],
    alpha=0.4,
    label="Tutte"
)

plt.scatter(
    pareto_df[viol_col],
    pareto_df[cov_col],
    s=120,
    label="Pareto"
)

# linea frontiera
pareto_sorted = pareto_df.sort_values(viol_col)

plt.plot(
    pareto_sorted[viol_col],
    pareto_sorted[cov_col],
    linewidth=2
)

for _, row in pareto_df.iterrows():
    plt.annotate(
        f"B{int(row['Numero moduli batterie'])}-PV{int(row['Picco coperto [%]'])}",
        (row[viol_col], row[cov_col]),
        fontsize=8
    )

plt.xlabel("Violazioni picco [%] ↓")
plt.ylabel("Copertura picchi [%] ↑")
plt.title("Frontiera di Pareto Tecnica")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
