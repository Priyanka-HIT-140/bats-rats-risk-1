# src/analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import statsmodels.api as sm

INP = Path("data/processed/landings_joined.csv")
FIG = Path("figures"); FIG.mkdir(parents=True, exist_ok=True)

# ---------- LOAD
df = pd.read_csv(INP)

# ---------- DESCRIPTIVES
# Risk rate overall
if "risk" in df.columns:
    risk_rate = df["risk"].mean()
    print(f"Risk-taking rate (mean of risk 0/1): {risk_rate:.3f}")
    pd.Series({"risk_mean": risk_rate}).to_csv(FIG / "00_risk_mean.csv")
else:
    print("Column 'risk' not found.")

# Risk by quartile of seconds_after_rat_arrival
if "sec_after_rat_quartile" in df.columns and "risk" in df.columns:
    risk_by_q = df.groupby("sec_after_rat_quartile")["risk"].mean().sort_index()
    ax = risk_by_q.plot(kind="bar")
    plt.title("Risk-taking rate by rat proximity (quartiles)")
    plt.ylabel("Mean risk")
    plt.xlabel("Rat proximity quartile (seconds_after_rat_arrival)")
    plt.tight_layout()
    plt.savefig(FIG / "01_risk_by_quartile.png")
    plt.clf()
    risk_by_q.to_csv(FIG / "01_risk_by_quartile.csv")

# Latency distribution + by quartile
if "bat_landing_to_food" in df.columns:
    df["bat_landing_to_food"].plot(kind="hist", bins=30)
    plt.title("Latency distribution (bat_landing_to_food, seconds)")
    plt.xlabel("seconds")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIG / "02_latency_hist.png")
    plt.clf()

    if "sec_after_rat_quartile" in df.columns:
        df.boxplot(column="bat_landing_to_food", by="sec_after_rat_quartile")
        plt.title("Latency by rat proximity quartile")
        plt.suptitle("")
        plt.xlabel("quartile")
        plt.ylabel("seconds")
        plt.tight_layout()
        plt.savefig(FIG / "03_latency_by_quartile.png")
        plt.clf()

# ---------- MODEL DIAGNOSTICS
needed_cols = [
    "risk","bat_landing_to_food","seconds_after_rat_arrival",
    "rat_minutes","hours_after_sunset","food_availability","bat_landing_number"
]
present = [c for c in needed_cols if c in df.columns]
print("\nColumns present:", present)

non_null = df[present].notna().sum().sort_values() if present else pd.Series(dtype=int)
print("\nNon-null counts:")
print(non_null)
non_null.to_csv(FIG / "04_non_null_counts.csv")

# ---------- HELPERS
def fit_logit(df_sub, cols, y="risk", tag=""):
    m = df_sub.dropna(subset=[y] + cols).copy()
    n = len(m)
    if n < 50:
        print(f"Skipped logit (rows={n}): {cols}")
        return None
    X = sm.add_constant(m[cols])
    mod = sm.Logit(m[y], X).fit(disp=False)
    or_ci = np.exp(pd.concat([mod.params, mod.conf_int()], axis=1))
    or_ci.columns = ["OR","2.5%","97.5%"]
    fn = FIG / f"05_logit_or_{'_'.join(cols)}{('_'+tag) if tag else ''}.csv"
    or_ci.round(3).to_csv(fn)
    print(f"\nLogit with {cols} (n={n}) -> saved {fn.name}")
    print(or_ci.round(3))
    return mod

def fit_glm_gamma(df_sub, cols, y="bat_landing_to_food", tag=""):
    m = df_sub.dropna(subset=[y] + cols).copy()
    n = len(m)
    if n < 50:
        print(f"Skipped GLM (rows={n}): {cols}")
        return None
    X = sm.add_constant(m[cols])
    mod = sm.GLM(m[y], X, family=sm.families.Gamma(sm.families.links.log())).fit()
    eff = pd.DataFrame({
        "coef": mod.params,
        "pct_change_per_unit": (np.exp(mod.params) - 1) * 100
    })
    fn = FIG / f"06_glm_eff_{'_'.join(cols)}{('_'+tag) if tag else ''}.csv"
    eff.round(3).to_csv(fn)
    print(f"\nGLM with {cols} (n={n}) -> saved {fn.name}")
    print(eff.round(3))
    return mod

# ---------- TIER 1: bivariate models (should run even with many NAs)
fit_logit(df, ["seconds_after_rat_arrival"])
fit_logit(df, ["rat_minutes"])

fit_glm_gamma(df, ["seconds_after_rat_arrival"])
fit_glm_gamma(df, ["rat_minutes"])

# ---------- TIER 2: add one control at a time (choose those with higher coverage)
for c in ["hours_after_sunset", "bat_landing_number", "food_availability"]:
    if c in df.columns:
        fit_logit(df, ["seconds_after_rat_arrival", c], tag="+1ctrl")
        fit_glm_gamma(df, ["seconds_after_rat_arrival", c], tag="+1ctrl")

# ---------- TIER 3: full models if enough rows remain
full_logit_cols = [c for c in ["seconds_after_rat_arrival","rat_minutes","hours_after_sunset","bat_landing_number","food_availability"] if c in df.columns]
fit_logit(df, full_logit_cols, tag="full")

full_glm_cols = [c for c in ["seconds_after_rat_arrival","rat_minutes","hours_after_sunset","bat_landing_number","food_availability"] if c in df.columns]
mod_glm = fit_glm_gamma(df, full_glm_cols, tag="full")

# Sensitivity for GLM: drop latency outliers if available
if mod_glm is None and "latency_outlier" in df.columns:
    # try sensitivity on a simpler spec (often has more rows)
    df_no = df[~df["latency_outlier"]].copy()
    fit_glm_gamma(df_no, ["seconds_after_rat_arrival"])
    fit_glm_gamma(df_no, ["seconds_after_rat_arrival","hours_after_sunset"], tag="no_outliers")

print("\nFigures and CSV outputs saved in /figures")
