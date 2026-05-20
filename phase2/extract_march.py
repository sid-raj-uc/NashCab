"""
Extract March 11, 2025 from HVFHV parquet and compute all MFG parameters:

  X_zt.npy        — demand matrix (n_zones, 1440): rides starting at zone z at minute t
  fare_mat.npy    — median driver_pay by zone pair (n_zones, n_zones)
  duration_mat.npy— median trip_time in minutes by zone pair (n_zones, n_zones)
  P_dest.npy      — O-D probability matrix (n_zones, n_zones): P(dest=z'|pickup=z)
  zone_ids.npy    — TLC zone IDs used (n_zones,)
  N.txt           — estimated total driver count
"""

import numpy as np
import pandas as pd
import os

RAW_PATH  = "phase2/tlc/fhvhv_tripdata_2025-03.parquet"
OUT_DIR   = "phase2/data"
TARGET_DATE = pd.Timestamp("2025-03-11").date()
T = 1440   # minutes in a day
UTILIZATION = 0.6

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load and filter to March 11
# ---------------------------------------------------------------------------
print("Loading March 2025 data...")
df = pd.read_parquet(RAW_PATH)
print(f"  Loaded {len(df):,} rows")

df["pickup_datetime"]  = df["pickup_datetime"].dt.floor("min")
df["dropoff_datetime"] = df["dropoff_datetime"].dt.floor("min")

df = df[df["pickup_datetime"].dt.date == TARGET_DATE].copy()
print(f"  March 11 trips: {len(df):,}")

# Keep only rows with valid zone IDs and positive fare/duration
df = df[
    df["PULocationID"].notna() & df["DOLocationID"].notna() &
    (df["driver_pay"] > 0) &
    (df["trip_time"] > 0)
].copy()
df["trip_time_min"] = df["trip_time"] / 60
print(f"  After cleaning: {len(df):,}")

# ---------------------------------------------------------------------------
# 2. Zone list — all zones that appear as pickup or dropoff
# ---------------------------------------------------------------------------
pu_zones = set(df["PULocationID"].unique())
do_zones = set(df["DOLocationID"].unique())
all_zones = sorted(pu_zones | do_zones)
zone_ids  = np.array(all_zones, dtype=np.int32)
n_zones   = len(zone_ids)
zone_idx  = {z: i for i, z in enumerate(zone_ids)}   # zone_id → index
print(f"  Zones: {n_zones}")

# ---------------------------------------------------------------------------
# 3. Demand matrix X[z, t] — rides starting at zone z at minute t
# ---------------------------------------------------------------------------
print("Computing X[z,t]...")
df["pu_idx"] = df["PULocationID"].map(zone_idx)
df["minute"] = df["pickup_datetime"].dt.hour * 60 + df["pickup_datetime"].dt.minute

X_zt = np.zeros((n_zones, T), dtype=np.float32)
for (z_idx, minute), count in df.groupby(["pu_idx", "minute"]).size().items():
    if 0 <= minute < T:
        X_zt[z_idx, minute] = count

print(f"  Total rides in X_zt: {X_zt.sum():.0f} (should match {len(df):,})")
print(f"  Max rides/minute at any zone: {X_zt.max():.0f}")
print(f"  Zones with zero demand all day: {(X_zt.sum(axis=1) == 0).sum()}")

# ---------------------------------------------------------------------------
# 4. Fare and duration matrices — median by zone pair
# ---------------------------------------------------------------------------
print("Computing fare and duration matrices...")
df["do_idx"] = df["DOLocationID"].map(zone_idx)

# Drop rows where zone not in our index (e.g. rare zone IDs)
df = df.dropna(subset=["pu_idx", "do_idx"])
df["pu_idx"] = df["pu_idx"].astype(int)
df["do_idx"] = df["do_idx"].astype(int)

# Citywide fallbacks
citywide_fare     = df["driver_pay"].median()
citywide_duration = df["trip_time_min"].median()
print(f"  Citywide median fare: ${citywide_fare:.2f}")
print(f"  Citywide median duration: {citywide_duration:.1f} min")

fare_mat     = np.full((n_zones, n_zones), citywide_fare,     dtype=np.float32)
duration_mat = np.full((n_zones, n_zones), citywide_duration, dtype=np.float32)

grouped = df.groupby(["pu_idx", "do_idx"]).agg(
    med_fare=("driver_pay",    "median"),
    med_dur =("trip_time_min", "median"),
    count   =("driver_pay",    "count"),
).reset_index()

for row in grouped.itertuples():
    fare_mat[row.pu_idx, row.do_idx]     = row.med_fare
    duration_mat[row.pu_idx, row.do_idx] = row.med_dur

# Self-trips: zero fare, zero duration
np.fill_diagonal(fare_mat, 0.0)
np.fill_diagonal(duration_mat, 0.0)

# Duration must be at least 1 minute
duration_mat = np.maximum(duration_mat, 1.0)

print(f"  Zone pairs with observed trips: {len(grouped):,} / {n_zones**2:,}")

# ---------------------------------------------------------------------------
# 5. O-D probability matrix P_dest[z, z']
# ---------------------------------------------------------------------------
print("Computing P_dest...")
od_counts = np.zeros((n_zones, n_zones), dtype=np.float64)
for row in grouped.itertuples():
    od_counts[row.pu_idx, row.do_idx] = row.count

# Normalize rows to get probabilities; fallback to uniform for zero rows
row_sums = od_counts.sum(axis=1, keepdims=True)
uniform  = np.ones((n_zones, n_zones)) / (n_zones - 1)
np.fill_diagonal(uniform, 0.0)

P_dest = np.where(row_sums > 0, od_counts / np.maximum(row_sums, 1e-12), uniform)
np.fill_diagonal(P_dest, 0.0)

# Re-normalize rows (diagonal zeroed may break sum=1)
row_sums2 = P_dest.sum(axis=1, keepdims=True)
P_dest = P_dest / np.maximum(row_sums2, 1e-12)
P_dest = P_dest.astype(np.float32)

print(f"  P_dest row sums (min/max): {P_dest.sum(axis=1).min():.4f} / {P_dest.sum(axis=1).max():.4f}")

# ---------------------------------------------------------------------------
# 6. Estimate N (total drivers)
# ---------------------------------------------------------------------------
print("Estimating N...")
trips_per_minute    = len(df) / T
median_duration_min = citywide_duration
N_on_trip           = trips_per_minute * median_duration_min
N                   = int(N_on_trip / UTILIZATION)
print(f"  Trips/minute:      {trips_per_minute:.1f}")
print(f"  Median duration:   {median_duration_min:.1f} min")
print(f"  Drivers on trip:   {N_on_trip:.0f}")
print(f"  Total N (÷{UTILIZATION}):   {N:,}")

# ---------------------------------------------------------------------------
# 7. Save everything
# ---------------------------------------------------------------------------
np.save(f"{OUT_DIR}/X_zt.npy",        X_zt)
np.save(f"{OUT_DIR}/fare_mat.npy",     fare_mat)
np.save(f"{OUT_DIR}/duration_mat.npy", duration_mat)
np.save(f"{OUT_DIR}/P_dest.npy",       P_dest)
np.save(f"{OUT_DIR}/zone_ids.npy",     zone_ids)

with open(f"{OUT_DIR}/N.txt", "w") as f:
    f.write(str(N))

print(f"\nSaved to {OUT_DIR}/")
print(f"  X_zt:         {X_zt.shape}")
print(f"  fare_mat:     {fare_mat.shape}")
print(f"  duration_mat: {duration_mat.shape}")
print(f"  P_dest:       {P_dest.shape}")
print(f"  zone_ids:     {zone_ids.shape}")
print(f"  N:            {N:,}")
print("\nDone.")
