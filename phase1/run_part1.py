"""
Part 1: MFG core loop experiments.

Runs three demand profiles (hotspot, uniform, two_hotspot) and produces:
  - convergence.png          — L1 vs outer iteration (log scale)
  - heatmap_{profile}.png    — time-averaged µ_idle reshaped to 7×7
  - value_{profile}.png      — value function V(z, t=0) reshaped to 7×7
  - demand_{profile}.png     — demand X[z] reshaped to 7×7
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from env import RideSharingEnv
from mfg import run_mfg

OUTPUT_DIR = "outputs/part1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MFG_KWARGS = dict(alpha=0.05, eps=0.01, max_iter=300, tau=0.1)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def plot_convergence(histories, labels, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for hist, lbl in zip(histories, labels):
        ax.semilogy(range(1, len(hist) + 1), hist, marker='o', ms=3, lw=1.5, label=lbl)
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("‖µ_new − µ_old‖₁  (log scale)")
    ax.set_title("MFG Fictitious-Play Convergence")
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    _save(fig, path)


def plot_heatmap(data_7x7, title, path, cmap='hot', annotate=True):
    fig, ax = plt.subplots(figsize=(6, 5))
    vmin, vmax = data_7x7.min(), data_7x7.max()
    im = ax.imshow(data_7x7, cmap=cmap, origin='upper', vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    if annotate:
        threshold = vmin + 0.5 * (vmax - vmin)
        for i in range(7):
            for j in range(7):
                v = data_7x7[i, j]
                color = 'white' if v > threshold else 'black'
                ax.text(j, i, f"{v:.3f}", ha='center', va='center', fontsize=5.5, color=color)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Run one scenario
# ---------------------------------------------------------------------------

def run_scenario(profile, label):
    print(f"\n{'='*60}")
    print(f"Profile: {label}")
    print(f"{'='*60}")

    env = RideSharingEnv(demand_profile=profile)
    print(f"Total rides/step: {env.X.sum():.2f}  |  λ_max = {env.lam.max():.5f}")

    mu_idle, V, pi, mean_accept, history = run_mfg(env, verbose=True, **MFG_KWARGS)

    print(f"Iterations: {len(history)}  |  Final L1: {history[-1]:.6f}")

    return env, mu_idle, V, pi, mean_accept, history


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def print_summary(label, env, mu_idle, mean_accept):
    T = env.T
    N = env.N

    mu_t = mu_idle[:, :T]               # (n, T) — exclude terminal column
    idle_frac_per_t = mu_t.sum(axis=0)  # fraction of drivers idle at each t
    busy_frac = 1.0 - idle_frac_per_t.mean()

    mu_avg = mu_t.mean(axis=1)           # time-averaged idle fraction per zone

    # Rides completed (MFNE): each step, min(supply, demand) * mean_accept
    # mean_accept[z,t]: average prob driver accepts when offered
    # matches[z,t] = min(lam[z], mu_t[z,t]) * mean_accept[z,t] * N
    matches_zt = np.minimum(env.lam[:, None], mu_t) * mean_accept   # (n, T)
    W_mfne = matches_zt.sum() * N

    # Social optimum (always accept): matches_opt = min(lam[z], mu_opt[z,t])
    # Use mu_idle from current result as proxy (proper LP in Part 2)
    matches_opt_zt = np.minimum(env.lam[:, None], mu_t)
    W_opt_approx = matches_opt_zt.sum() * N

    print(f"\n[{label}]")
    print(f"  Avg busy fraction  : {busy_frac:.3f}")
    print(f"  Peak µ_idle (avg)  : {mu_avg.max():.4f}  at zone {mu_avg.argmax()} "
          f"(row {mu_avg.argmax()//7}, col {mu_avg.argmax()%7})")
    print(f"  Min  µ_idle (avg)  : {mu_avg.min():.4f}  at zone {mu_avg.argmin()}")
    print(f"  W_MFNE  (rides)    : {W_mfne:.0f}")
    print(f"  W_opt   (approx)   : {W_opt_approx:.0f}")
    if W_opt_approx > 0:
        print(f"  PoA (approx)       : {W_opt_approx / W_mfne:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    profiles = [
        ('hotspot',     'Single Hotspot (center 3,3)'),
        ('uniform',     'Uniform Demand'),
        ('two_hotspot', 'Two Hotspots (3,3) and (1,5)'),
    ]

    results = {}
    for profile, label in profiles:
        env, mu_idle, V, pi, mean_accept, history = run_scenario(profile, label)
        results[profile] = (env, mu_idle, V, pi, mean_accept, history, label)

    # --- Convergence plot ---
    histories = [results[p][5] for p, _ in profiles]
    labels    = [results[p][6] for p, _ in profiles]
    plot_convergence(histories, labels, f"{OUTPUT_DIR}/convergence.png")

    # --- Per-profile plots ---
    for profile, label in profiles:
        env, mu_idle, V, pi, mean_accept, history, lbl = results[profile]

        T = env.T
        mu_avg = mu_idle[:, :T].mean(axis=1).reshape(7, 7)
        plot_heatmap(mu_avg,
                     f"{lbl}: Time-Averaged µ_idle",
                     f"{OUTPUT_DIR}/heatmap_{profile}.png",
                     cmap='YlOrBr')

        plot_heatmap(V[:, 0].reshape(7, 7),
                     f"{lbl}: Value Function V(z, t=0)",
                     f"{OUTPUT_DIR}/value_{profile}.png",
                     cmap='YlGnBu')

        plot_heatmap(env.X.reshape(7, 7),
                     f"{lbl}: Demand X[z] (rides/step)",
                     f"{OUTPUT_DIR}/demand_{profile}.png",
                     cmap='YlOrRd')

        print_summary(lbl, env, mu_idle, mean_accept)

    print("\nDone. All outputs saved to", OUTPUT_DIR)


if __name__ == '__main__':
    main()
