import numpy as np
import pandas as pd

df_risultati = pd.read_csv("risultati_tesi_Scenario_4_PV_[1]_0_fasce.csv")
# =========================
# FUNZIONE DI SCORING MULTI-OBIETTIVO
# =========================

alpha = 0.6   # peso copertura picchi
beta = 0.4    # penalità violazioni
gamma = 0.3   # peso economico (IRR o risparmio)

df_risultati["Score"] = (
    gamma * df_risultati["IRR [%]"] +
    alpha * df_risultati["Copertura picchi [%]"] -
    beta * df_risultati["Violazioni picco [%]"]
)

# =========================
# NORMALIZZAZIONE (IMPORTANTE)
# =========================

cols = ["IRR [%]", "Copertura picchi [%]", "Violazioni picco [%]"]

for c in cols:
    df_risultati[c + "_norm"] = (
        (df_risultati[c] - df_risultati[c].min()) /
        (df_risultati[c].max() - df_risultati[c].min() + 1e-9)
    )

df_risultati["Score_norm"] = (
    0.4 * df_risultati["IRR [%]_norm"] +
    0.4 * df_risultati["Copertura picchi [%]_norm"] -
    0.2 * df_risultati["Violazioni picco [%]_norm"]
)

# =========================
# BEST SOLUTION
# =========================

best = df_risultati.sort_values("Score_norm", ascending=False).iloc[0]

print("SOLUZIONE OTTIMA MULTI-OBIETTIVO")
print(best[[
    "Numero moduli batterie",
    "Picco coperto [%]",
    "IRR [%]",
    "Copertura picchi [%]",
    "Violazioni picco [%]"
]])