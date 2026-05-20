import numpy as np
from tabular_rl import backward_induction


def _always_accept_mu(env):
    """
    Warm-start mean field: simulate forward with an always-accept policy.

    Every idle driver accepts any offered ride; p_offer = min(1, lam/mu_idle).
    This gives a physically consistent starting distribution (some fraction
    busy at every t>0) rather than the wrong 1/n-everywhere initialization.
    """
    n = env.n
    T = env.T

    mask = ~np.eye(n, dtype=bool)
    z_dst = np.tile(np.arange(n), (n, 1))
    z_dst_flat = z_dst[mask]
    dist_flat = env.dist[mask].astype(int)

    mu = np.zeros((n, T + 1))
    mu[:, 0] = 1.0 / n

    for t in range(T):
        mu_t = mu[:, t]
        # With always-accept (mean_accept=1): p_offer = min(1, lam/mu_t)
        p_offer = np.where(mu_t > 1e-12, np.minimum(1.0, env.lam / mu_t), 1.0)

        # All offered drivers accept; uniform destination
        f_accept = mu_t[:, None] * p_offer[:, None] * mask / (n - 1)
        f_stay = mu_t - f_accept.sum(axis=1)
        mu[:, t + 1] += f_stay

        t_arr_flat = np.minimum(t + dist_flat, T)
        np.add.at(mu, (z_dst_flat, t_arr_flat), f_accept[mask])

    return mu


def forward_simulation(env, pi, mean_accept):
    """
    Simulate the forward flow of drivers given policy pi and mean_accept.

    Starting from a uniform idle distribution at t=0, propagate each time step:
      - Drivers who get an offer and accept → depart z, arrive at z' at t+d(z,z')
      - Everyone else (no offer, or reject) → remain idle at z at t+1

    The offer probability p_offer is recomputed from the evolving mu_idle so
    this is a self-consistent forward pass (no outer mu_idle needed).

    Parameters
    ----------
    env          : RideSharingEnv
    pi           : (n, n, T) accept probabilities from backward_induction
    mean_accept  : (n, T)    average acceptance rates from backward_induction

    Returns
    -------
    mu_idle : (n, T+1)  fraction of drivers idle at zone z at time t
    """
    n = env.n
    T = env.T

    mu_idle = np.zeros((n, T + 1))
    mu_idle[:, 0] = 1.0 / n    # uniform initial distribution

    # Precompute constant scatter indices (same for every t)
    mask = ~np.eye(n, dtype=bool)                        # (n, n)
    z_dst = np.tile(np.arange(n), (n, 1))               # (n, n), z_dst[z, z'] = z'
    z_dst_flat = z_dst[mask]                             # (n*(n-1),)
    dist_flat = env.dist[mask].astype(int)               # (n*(n-1),) distances for non-self pairs

    for t in range(T):
        mu_t = mu_idle[:, t]   # (n,)

        # Offer probability: same formula as backward_induction (consistent fixed-point)
        p_offer = np.where(
            mu_t > 1e-12,
            np.minimum(1.0, env.lam / mu_t),
            1.0,
        )   # (n,)

        pi_t = pi[:, :, t]   # (n, n)

        # Flow of drivers that accept a ride from z to z':
        #   f_accept[z, z'] = mu_t[z] * p_offer[z] * pi_t[z, z'] / (n-1)
        # (destination uniform over n-1 non-self zones)
        f_accept = mu_t[:, None] * p_offer[:, None] * pi_t * mask / (n - 1)   # (n, n)

        # Drivers that remain idle at z (no offer OR rejected)
        f_stay = mu_t - f_accept.sum(axis=1)   # (n,)
        mu_idle[:, t + 1] += f_stay

        # Scatter accepted drivers to their arrival zone/time
        t_arr_flat = np.minimum(t + dist_flat, T)   # (n*(n-1),)
        f_accept_flat = f_accept[mask]              # (n*(n-1),)

        np.add.at(mu_idle, (z_dst_flat, t_arr_flat), f_accept_flat)

    return mu_idle


def run_mfg(env, alpha=0.1, eps=1e-4, max_iter=300, tau=0.1, verbose=True):
    """
    Fictitious play to find the Mean-Field Nash Equilibrium.

    Loop:
      1. Backward induction  → V, π, mean_accept   (given current µ_idle)
      2. Forward simulation  → µ̂_idle              (flow induced by π)
      3. Smooth update       → µ_idle ← α·µ̂ + (1-α)·µ_idle
      4. Stop when ‖µ_new − µ_old‖₁ < eps

    Parameters
    ----------
    env      : RideSharingEnv
    alpha    : float  smoothing step size (default 0.1)
    eps      : float  L1 convergence threshold over full (n, T+1) tensor (default 1e-4)
    max_iter : int    maximum outer iterations (default 300)
    tau      : float  sigmoid temperature for backward induction (default 0.1)
    verbose  : bool

    Returns
    -------
    mu_idle      : (n, T+1)  equilibrium idle distribution
    V            : (n, T+1)  equilibrium value function
    pi           : (n, n, T) equilibrium accept policy
    mean_accept  : (n, T)    equilibrium mean acceptance rates
    l1_history   : list of float  L1 distances per iteration
    """
    # Warm-start: physically consistent distribution (not the wrong all-1/n flat init)
    mu_idle = _always_accept_mu(env)
    if verbose:
        print(f"  Warm start: idle fraction at t=250 = {mu_idle[:, 250].sum():.3f}")

    l1_history = []

    for k in range(max_iter):
        # --- Inner solve: backward induction under current mean field ---
        V, pi, mean_accept = backward_induction(env, mu_idle, tau=tau)

        # --- Forward simulation: flow induced by the new policy ---
        mu_new = forward_simulation(env, pi, mean_accept)

        # --- Smoothed update ---
        mu_next = alpha * mu_new + (1.0 - alpha) * mu_idle

        # --- Convergence check (L1 over full tensor) ---
        l1 = float(np.abs(mu_next - mu_idle).sum())
        l1_history.append(l1)

        if verbose:
            print(f"  iter {k + 1:3d}:  L1 = {l1:.6f}")

        mu_idle = mu_next

        if l1 < eps:
            if verbose:
                print(f"Converged at iteration {k + 1}.")
            break
    else:
        if verbose:
            print(f"Warning: did not converge in {max_iter} iterations (final L1 = {l1:.6f}).")

    return mu_idle, V, pi, mean_accept, l1_history
