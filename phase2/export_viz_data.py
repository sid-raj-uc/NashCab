"""
Export visualization data for the NashCab web map.

Outputs (phase2/viz_data/):
  taxi_zones.geojson   — NYC TLC zone polygons (WGS84)
  viz_data.json        — µ_idle snapshots at key iterations + hourly demand
"""

import os, sys, json
import numpy as np
import geopandas as gpd

sys.path.insert(0, os.path.dirname(__file__))
from env_real import RideSharingEnvReal
from mfg_real import _warm_start, forward_simulation
from tabular_rl_real import backward_induction

OUT_DIR = os.path.join(os.path.dirname(__file__), "viz_data")
os.makedirs(OUT_DIR, exist_ok=True)

SNAP_ITERS = {1, 5, 10, 25, 50, 100, 150}   # save µ at these iterations
ALPHA = 0.02
TAU   = 0.1
EPS   = 1.0
MAX_ITER = 200


# ── 1. Export GeoJSON ────────────────────────────────────────────────────────

def export_geojson():
    shp = "/tmp/taxi_zones/taxi_zones/taxi_zones.shp"
    gdf = gpd.read_file(shp).to_crs("EPSG:4326")
    gdf = gdf[["LocationID", "zone", "borough", "geometry"]]
    gdf.to_file(f"{OUT_DIR}/taxi_zones.geojson", driver="GeoJSON")
    print(f"  GeoJSON: {len(gdf)} zones → {OUT_DIR}/taxi_zones.geojson")


# ── 2. Run MFG, capture snapshots ───────────────────────────────────────────

def run_and_export():
    env = RideSharingEnvReal()
    env.summary()

    zone_ids = env.zone_ids.tolist()

    # Hourly demand (X_zt summed per hour, normalized to fraction of daily total)
    hourly_demand = {}
    daily_total = env.X_zt.sum(axis=1)  # (n,) total per zone
    for h in range(24):
        cols = env.X_zt[:, h*60:(h+1)*60].sum(axis=1)
        # normalize so max = 1 for color scaling
        mx = cols.max()
        hourly_demand[str(h)] = (cols / mx if mx > 0 else cols).tolist()

    # Snapshots dict: key = iteration label, value = (n,) time-avg µ_idle
    snapshots = {}

    print("\nWarm start...")
    mu_idle, R = _warm_start(env)
    snap = mu_idle[:, :env.T].mean(axis=1)
    snap = (snap / snap.max()).tolist()
    snapshots["warm_start"] = snap
    print("  warm start done")

    print("\nRunning outer loop...")
    l1_history = []

    for k in range(1, MAX_ITER + 1):
        V, pi, mean_accept = backward_induction(env, mu_idle, R, tau=TAU)
        mu_new, R_new      = forward_simulation(env, pi, mean_accept)

        mu_next = ALPHA * mu_new  + (1 - ALPHA) * mu_idle
        R_next  = ALPHA * R_new   + (1 - ALPHA) * R

        l1 = float(np.abs(mu_next - mu_idle).sum())
        l1_history.append(l1)
        print(f"  iter {k:3d}: L1 = {l1:.4f}")

        mu_idle = mu_next
        R       = R_next

        if k in SNAP_ITERS or l1 < EPS:
            snap = mu_idle[:, :env.T].mean(axis=1)
            snap = (snap / snap.max()).tolist()
            snapshots[str(k)] = snap
            if l1 < EPS:
                print(f"  Converged at iteration {k}")
                snapshots["final"] = snap
                break

    # Final snapshot if we hit max_iter
    if "final" not in snapshots:
        snap = mu_idle[:, :env.T].mean(axis=1)
        snap = (snap / snap.max()).tolist()
        snapshots["final"] = snap

    # Hourly µ_idle from final converged run (averaged across zones)
    # shape: 24 hours → (n,) normalized idle fraction
    hourly_mu = {}
    for h in range(24):
        cols = mu_idle[:, h*60:min((h+1)*60, env.T)].mean(axis=1)
        mx = cols.max()
        hourly_mu[str(h)] = (cols / mx if mx > 0 else cols).tolist()

    out = {
        "zone_ids":      zone_ids,
        "l1_history":    l1_history,
        "snapshots":     snapshots,
        "hourly_demand": hourly_demand,
        "hourly_mu":     hourly_mu,
    }

    path = f"{OUT_DIR}/viz_data.json"
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"\n  viz_data.json written ({os.path.getsize(path)//1024} KB)")


if __name__ == "__main__":
    print("=== Exporting GeoJSON ===")
    export_geojson()
    print("\n=== Running MFG (saves snapshots) ===")
    run_and_export()
    print("\nDone. Files in phase2/viz_data/")
