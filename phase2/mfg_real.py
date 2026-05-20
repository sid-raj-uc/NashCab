"""
Phase 2 MFG outer loop.

Key differences from Phase 1:
  - Ride pool R[z,t] tracked with 5-minute expiry (5 age cohorts)
  - Destinations scatter-weighted by P_dest[z,z']
  - Arrival times from duration_mat
  - Both mu_idle and R are smoothed in the outer loop
  - Initial distribution proportional to daily pickups (env.mu0)
"""

import numpy as np
from tabular_rl_real import backward_induction


# ---------------------------------------------------------------------------
# Shared scatter index precomputation
# ---------------------------------------------------------------------------

def _precompute_scatter(env):
    n = env.n
    z_dst_flat  = np.tile(np.arange(n), n)       # (n²,) destination zone indices
    dur_flat    = env.duration_mat.flatten()       # (n²,) durations
    P_dest_flat = env.P_dest.flatten()             # (n²,) O-D probs (for always-accept)
    return z_dst_flat, dur_flat, P_dest_flat


# ---------------------------------------------------------------------------
# Ride pool helpers
# ---------------------------------------------------------------------------

def _pool_step(pool, X_t, f_accept_sum, N):
    """
    Update the ride pool for one minute.

    pool         : (n, 5) ride counts by age cohort (modified in-place)
    X_t          : (n,)   new rides arriving this minute
    f_accept_sum : (n,)   fraction of drivers that accepted (mu-fraction units)
    N            : int    total drivers

    Returns R_t  : (n,) total pool before acceptance (for recording)
    """
    # Add new rides (age 0)
    pool[:, 0] = X_t
    R_t = pool.sum(axis=1)   # total pool before acceptance

    # Fraction of pool consumed by accepting drivers
    rides_taken    = f_accept_sum * N                              # (n,) ride counts
    frac_taken     = np.where(R_t > 1e-9,
                              rides_taken / np.maximum(R_t, 1e-12),
                              0.0)
    frac_taken     = np.minimum(frac_taken, 1.0)

    # Shrink all cohorts
    pool *= (1.0 - frac_taken[:, None])

    # Age: shift cohorts (age-4 rides expire — overwritten by shift)
    pool[:, 1:] = pool[:, :-1]
    pool[:, 0]  = 0.0   # cleared; next minute will add new rides

    return R_t


# ---------------------------------------------------------------------------
# Warm start: always-accept forward simulation
# ---------------------------------------------------------------------------

def _warm_start(env):
    """
    Simulate one full day where every driver accepts every offered ride.
    Returns a physically consistent (mu_idle, R) trajectory as starting guess.
    """
    n, T, N = env.n, env.T, env.N
    z_dst_flat, dur_flat, _ = _precompute_scatter(env)

    mu = np.zeros((n, T + 1))
    mu[:, 0] = env.mu0

    pool = np.zeros((n, 5))
    R    = np.zeros((n, T))

    for t in range(T):
        mu_t = mu[:, t]

        # Pool before acceptance
        pool[:, 0] = env.X_zt[:, t]
        R_t = pool.sum(axis=1)
        R[:, t] = R_t

        # Offer probability
        idle_count = mu_t * N
        p_offer = np.where(
            idle_count > 1e-6,
            np.minimum(1.0, R_t / np.maximum(idle_count, 1e-12)),
            0.0,
        )

        # Always-accept: f_accept[z,z'] = mu[z] * p_offer[z] * P_dest[z,z']
        f_accept = mu_t[:, None] * p_offer[:, None] * env.P_dest   # (n, n)

        # Driver flow
        f_stay = mu_t - f_accept.sum(axis=1)
        mu[:, t + 1] += f_stay

        t_arr_flat = np.minimum(t + dur_flat, T)
        np.add.at(mu, (z_dst_flat, t_arr_flat), f_accept.flatten())

        # Ride pool update
        _pool_step(pool, env.X_zt[:, t], f_accept.sum(axis=1), N)

    return mu, R


# ---------------------------------------------------------------------------
# Forward simulation under policy pi
# ---------------------------------------------------------------------------

def forward_simulation(env, pi, mean_accept):
    """
    Simulate forward flow of drivers given policy pi.

    Parameters
    ----------
    env          : RideSharingEnvReal
    pi           : (n, n, T)  accept probabilities from backward_induction
    mean_accept  : (n, T)     P_dest-weighted mean acceptance rates

    Returns
    -------
    mu_idle : (n, T+1)  realized idle driver fractions
    R       : (n, T)    realized ride pool counts
    """
    n, T, N = env.n, env.T, env.N
    z_dst_flat, dur_flat, _ = _precompute_scatter(env)

    mu_idle = np.zeros((n, T + 1))
    mu_idle[:, 0] = env.mu0

    pool = np.zeros((n, 5))
    R    = np.zeros((n, T))

    for t in range(T):
        mu_t = mu_idle[:, t]

        pool[:, 0] = env.X_zt[:, t]
        R_t = pool.sum(axis=1)
        R[:, t] = R_t

        idle_count = mu_t * N
        p_offer = np.where(
            idle_count > 1e-6,
            np.minimum(1.0, R_t / np.maximum(idle_count, 1e-12)),
            0.0,
        )

        pi_t     = pi[:, :, t]   # (n, n)
        f_accept = mu_t[:, None] * p_offer[:, None] * env.P_dest * pi_t   # (n, n)

        f_stay = mu_t - f_accept.sum(axis=1)
        mu_idle[:, t + 1] += f_stay

        t_arr_flat = np.minimum(t + dur_flat, T)
        np.add.at(mu_idle, (z_dst_flat, t_arr_flat), f_accept.flatten())

        _pool_step(pool, env.X_zt[:, t], f_accept.sum(axis=1), N)

    return mu_idle, R


# ---------------------------------------------------------------------------
# Outer MFG loop
# ---------------------------------------------------------------------------

def run_mfg(env, alpha=0.05, eps=0.01, max_iter=300, tau=0.1, verbose=True):
    """
    Fictitious play to find the Mean-Field Nash Equilibrium.

    Loop:
      1. Backward induction  → V, π, mean_accept   (given current µ, R)
      2. Forward simulation  → µ̂, R̂               (flow induced by π)
      3. Smooth update       → µ ← α·µ̂ + (1-α)·µ
                               R ← α·R̂ + (1-α)·R
      4. Stop when ‖µ_new − µ_old‖₁ < eps

    Returns
    -------
    mu_idle     : (n, T+1)
    R           : (n, T)
    V           : (n, T+1)
    pi          : (n, n, T)
    mean_accept : (n, T)
    l1_history  : list of float
    """
    if verbose:
        print("Warm starting...")
    mu_idle, R = _warm_start(env)
    if verbose:
        print(f"  Idle fraction at t=480 (8am): {mu_idle[:, 480].sum():.3f}")
        print(f"  Idle fraction at t=180 (3am): {mu_idle[:, 180].sum():.3f}")

    l1_history = []

    for k in range(max_iter):
        V, pi, mean_accept = backward_induction(env, mu_idle, R, tau=tau)
        mu_new, R_new      = forward_simulation(env, pi, mean_accept)

        mu_next = alpha * mu_new  + (1.0 - alpha) * mu_idle
        R_next  = alpha * R_new   + (1.0 - alpha) * R

        l1 = float(np.abs(mu_next - mu_idle).sum())
        l1_history.append(l1)

        if verbose:
            print(f"  iter {k + 1:3d}:  L1 = {l1:.6f}")

        mu_idle = mu_next
        R       = R_next

        if l1 < eps:
            if verbose:
                print(f"Converged at iteration {k + 1}.")
            break
    else:
        if verbose:
            print(f"Warning: did not converge in {max_iter} iterations (final L1={l1:.6f}).")

    return mu_idle, R, V, pi, mean_accept, l1_history
