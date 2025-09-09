# src/data_prep.py
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

# ---- Load
d1 = pd.read_csv(RAW / "dataset1.csv")
d2 = pd.read_csv(RAW / "dataset2.csv")

# ---- Helper: parse any likely datetime columns
def parse_datetimes(df):
    for col in df.columns:
        name = col.lower()
        if any(k in name for k in ["time", "date", "timestamp", "start", "end"]):
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            except Exception:
                pass
    return df

d1 = parse_datetimes(d1)
d2 = parse_datetimes(d2)

# ---- Pick a datetime to anchor the 30-min window in each dataset
def pick_dt(df, prefs=("start_time","time","timestamp","datetime","record_time","date_time","start")):
    dts = [c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)]
    if not dts:
        return None
    for p in prefs:
        for c in dts:
            if c.lower() == p:
                return c
    return dts[0]

dt1 = pick_dt(d1)
dt2 = pick_dt(d2)

if dt1 is None or dt2 is None:
    raise RuntimeError(
        f"Could not find datetime columns. Found in d1: {[c for c in d1.columns]}, d2: {[c for c in d2.columns]}"
    )

# ---- Floor to 30-minute windows and join
d1["window_30m"] = d1[dt1].dt.floor("30min")
d2["window_30m"] = d2[dt2].dt.floor("30min")

joined = d1.merge(d2, on="window_30m", how="left", suffixes=("_d1","_d2"))

# ---- Ensure expected columns exist (create safely if missing)
for col, default in [
    ("seconds_after_rat_arrival", np.nan),
    ("bat_landing_to_food", np.nan),
    ("risk", np.nan),
    ("rat_minutes", 0),
    ("rat_arrival_number", 0),
    ("hours_after_sunset", np.nan),
    ("food_availability", np.nan),
    ("bat_landing_number", np.nan),
]:
    if col not in joined.columns:
        joined[col] = default

# ---- Feature engineering
# quartiles of rat proximity (seconds_after_rat_arrival)
if joined["seconds_after_rat_arrival"].notna().sum() > 0:
    joined["sec_after_rat_quartile"] = pd.qcut(
        joined["seconds_after_rat_arrival"], q=4, duplicates="drop"
    ).astype(str)
else:
    joined["sec_after_rat_quartile"] = "unknown"

# latency outliers
lat = joined["bat_landing_to_food"]
q1, q3 = lat.quantile([0.25, 0.75])
iqr = q3 - q1
joined["latency_outlier"] = lat > (q3 + 3 * iqr)

# simple rat-present flag (any rat minutes in window > 0)
joined["rat_present_now"] = (joined["rat_minutes"] > 0).fillna(False)

# ---- Save outputs
joined.to_csv(OUT / "landings_joined.csv", index=False)

# small sanity summary
summary = {
    "rows_joined": len(joined),
    "dt1_used": dt1,
    "dt2_used": dt2,
    "risk_value_counts": joined["risk"].value_counts(dropna=False).to_dict(),
    "rat_minutes_nonzero": int((joined["rat_minutes"]>0).sum()),
}
pd.Series(summary, dtype="object").to_json(OUT / "prep_summary.json", indent=2)
print("Saved:", OUT / "landings_joined.csv")
print("Prep summary:", summary)
