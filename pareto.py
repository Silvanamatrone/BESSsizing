import pandas as pd
import numpy as np

df_base = pd.read_csv("risultati_tesi_Scenario_4_PV_[1]_0_uno.csv")

# =========================
# PARAMETRI
# =========================
lambda_list = np.linspace(0, 1, 21)  # sensitivity su λ
target_dou = 0.7

cov_col = "Copertura picchi [%]"
util_col = "Risparmio annuo [€]"

# =========================
# FUNZIONE PARETO
# =========================
def pareto_mask(df, cov_col, util_col, cost_col):
    mask = []
    for i in range(len(df)):
        dominated = False
        for j in range(len(df)):
            if i == j:
                continue

            better_or_equal = (
                df.loc[j, cov_col] >= df.loc[i, cov_col] and
                df.loc[j, util_col] >= df.loc[i, util_col] and
                df.loc[j, cost_col] <= df.loc[i, cost_col]
            )

            strictly_better = (
                df.loc[j, cov_col] > df.loc[i, cov_col] or
                df.loc[j, util_col] > df.loc[i, util_col] or
                df.loc[j, cost_col] < df.loc[i, cost_col]
            )

            if better_or_equal and strictly_better:
                dominated = True
                break

        mask.append(not dominated)

    return mask


# =========================
# SENSITIVITY ANALYSIS
# =========================
results = []

for lamb in lambda_list:

    df = df_base.copy()

    # funzione obiettivo multi-criterio
    df["parametro"] = (
        df["LCOS"] +
        lamb * (df["SOC based utilization"] - target_dou) ** 2
    )

    cost_col = "parametro"

    pareto = df[pareto_mask(df, cov_col, util_col, cost_col)]

    # seleziono la miglior soluzione nel Pareto (min parametro)
    best = pareto.loc[pareto["parametro"].idxmin()]

    results.append({
        "lambda": lamb,
        "pareto_size": len(pareto),
        "best_param": best["parametro"],
        "copertura": best[cov_col],
        "risparmio": best[util_col],
        "lcos": best["LCOS"],
        "dou": best["SOC based utilization"]
    })

sensitivity_df = pd.DataFrame(results)

print("\n=== SENSITIVITY SU λ ===\n")
print(sensitivity_df)


# =========================
# SCELTA λ OTTIMA (KNEE APPROX)
# =========================

# normalizzo per trovare knee semplice
s_df = sensitivity_df.copy()

s_df["cop_norm"] = (s_df["copertura"] - s_df["copertura"].min()) / (s_df["copertura"].max() - s_df["copertura"].min())
s_df["risp_norm"] = (s_df["risparmio"] - s_df["risparmio"].min()) / (s_df["risparmio"].max() - s_df["risparmio"].min())

# distanza da ideale (1,1)
s_df["knee_score"] = (1 - s_df["cop_norm"])**2 + (1 - s_df["risp_norm"])**2

best_lambda = s_df.loc[s_df["knee_score"].idxmin(), "lambda"]

print("\nBEST λ (knee):", best_lambda)


# =========================
# PARETO FINALE CON λ OTTIMO
# =========================

df_final = df_base.copy()

df_final["parametro"] = (
    df_final["LCOS"] +
    best_lambda * (df_final["SOC based utilization"] - target_dou) ** 2
)

pareto_final = df_final[pareto_mask(df_final, cov_col, util_col, "parametro")]

pareto_final = pareto_final.sort_values(cov_col, ascending=False)

print("\n=== PARETO FINALE ===\n")
print(pareto_final[[cov_col, util_col, "LCOS", "SOC based utilization", "parametro"]])