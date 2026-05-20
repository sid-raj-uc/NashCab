"""
Run Phase 2 MFG on March 11, 2025 NYC HVFHV data and produce output plots.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from env_real import RideSharingEnvReal
from mfg_real import run_mfg

OUTPUT_DIR = "phase2/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Convergence plot
# ---------------------------------------------------------------------------

def plot_convergence(history, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(range(1, len(history) + 1), history, marker="o", ms=3, lw=1.5)
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("‖µ_new − µ_old‖₁  (log scale)")
    ax.set_title("Phase 2 MFG Convergence — March 11, 2025")
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Time-averaged mu_idle heatmap (sorted bar chart over zones)
# ---------------------------------------------------------------------------

def plot_mu_heatmap(mu_idle, env, path):
    T = env.T
    mu_avg = mu_idle[:, :T].mean(axis=1)   # (n,) time-averaged idle fraction

    order = np.argsort(mu_avg)[::-1]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(env.n), mu_avg[order], color="steelblue", width=0.8)
    ax.set_xticks(range(0, env.n, 10))
    ax.set_xticklabels(env.zone_ids[order][::10], rotation=90, fontsize=7)
    ax.set_xlabel("TLC Zone ID (sorted by avg idle fraction)")
    ax.set_ylabel("Time-averaged µ_idle")
    ax.set_title("Equilibrium Idle Driver Distribution — March 11, 2025")
    _save(fig, path)
    return mu_avg


# ---------------------------------------------------------------------------
# Hourly idle fraction over the day
# ---------------------------------------------------------------------------

def plot_idle_over_day(mu_idle, env, path):
    hourly_idle = np.array([
        mu_idle[:, h * 60:(h + 1) * 60].sum(axis=0).mean()   # avg across zones and minutes
        for h in range(24)
    ])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(24), hourly_idle, marker="o", lw=2, color="coral")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Avg idle fraction across all zones")
    ax.set_title("Idle Driver Fraction Over the Day")
    ax.set_xticks(range(24))
    ax.grid(True, alpha=0.3)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Value function at t=0
# ---------------------------------------------------------------------------

def plot_value(V, env, path):
    v0 = V[:, 0]
    order = np.argsort(v0)[::-1]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(env.n), v0[order], color="mediumseagreen", width=0.8)
    ax.set_xticks(range(0, env.n, 10))
    ax.set_xticklabels(env.zone_ids[order][::10], rotation=90, fontsize=7)
    ax.set_xlabel("TLC Zone ID (sorted by value)")
    ax.set_ylabel("V(z, t=0)  — expected earnings ($)")
    ax.set_title("Equilibrium Value Function at t=0 — March 11, 2025")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Mean acceptance rate over the day (citywide average)
# ---------------------------------------------------------------------------

def plot_acceptance(mean_accept, env, path):
    hourly_accept = np.array([
        mean_accept[:, h * 60:(h + 1) * 60].mean()
        for h in range(24)
    ])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(24), hourly_accept, marker="o", lw=2, color="mediumpurple")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean acceptance rate (citywide)")
    ax.set_title("Driver Acceptance Rate Over the Day")
    ax.set_xticks(range(24))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def print_summary(env, mu_idle, mean_accept, R):
    T, N = env.T, env.N
    mu_t = mu_idle[:, :T]

    idle_frac_per_t = mu_t.sum(axis=0)
    busy_frac       = 1.0 - idle_frac_per_t.mean()

    mu_avg = mu_t.mean(axis=1)

    # Rides matched: min(R[z,t], idle_count[z,t]) * mean_accept[z,t]
    idle_count = mu_t * N
    matched = np.minimum(R, idle_count) * mean_accept
    W_mfne   = matched.sum()

    matched_opt = np.minimum(R, idle_count)
    W_opt = matched_opt.sum()

    poa = W_opt / W_mfne if W_mfne > 0 else float("inf")

    print("\n=== EQUILIBRIUM SUMMARY ===")
    print(f"  Zones                  : {env.n}")
    print(f"  Total drivers N        : {N:,}")
    print(f"  Total rides (demand)   : {env.X_zt.sum():.0f}")
    print(f"  Avg busy fraction      : {busy_frac:.3f}")
    print(f"  Peak µ_idle zone       : {env.zone_ids[mu_avg.argmax()]}  ({mu_avg.max():.5f})")
    print(f"  Min  µ_idle zone       : {env.zone_ids[mu_avg.argmin()]}  ({mu_avg.min():.5f})")
    print(f"  Citywide mean_accept   : {mean_accept.mean():.3f}")
    print(f"  W_MFNE  (rides matched): {W_mfne:.0f}")
    print(f"  W_opt   (approx)       : {W_opt:.0f}")
    print(f"  PoA                    : {poa:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading environment...")
    env = RideSharingEnvReal()
    env.summary()

    print("\nRunning MFG...")
    mu_idle, R, V, pi, mean_accept, history = run_mfg(
        env,
        alpha=0.02,
        eps=1.0,
        max_iter=500,
        tau=0.1,
        verbose=True,
    )

    print(f"\nIterations: {len(history)}  |  Final L1: {history[-1]:.6f}")

    print("\nGenerating plots...")
    plot_convergence(history,         f"{OUTPUT_DIR}/convergence.png")
    plot_mu_heatmap(mu_idle, env,     f"{OUTPUT_DIR}/heatmap_mu.png")
    plot_idle_over_day(mu_idle, env,  f"{OUTPUT_DIR}/idle_over_day.png")
    plot_value(V, env,                f"{OUTPUT_DIR}/value_function.png")
    plot_acceptance(mean_accept, env, f"{OUTPUT_DIR}/acceptance_rate.png")

    print_summary(env, mu_idle, mean_accept, R)
    print(f"\nDone. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
