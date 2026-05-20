"""
Backward induction for Phase 2 MFG.

Key differences from Phase 1:
  - p_offer uses ride pool R[z,t] (counts) instead of fixed lambda
  - Destinations weighted by P_dest[z,z'] instead of uniform 1/(n-1)
  - Arrival time from duration_mat[z,z'] instead of Manhattan distance
  - Fare from fare_mat[z,z'] instead of fare_rate * dist
"""

import numpy as np


def backward_induction(env, mu_idle, R, tau=0.1):
    """
    Finite-horizon backward induction given fixed mean field (mu_idle, R).

    Parameters
    ----------
    env      : RideSharingEnvReal
    mu_idle  : (n, T+1)  idle driver fraction at each zone and minute
    R        : (n, T)    ride pool counts at each zone and minute
    tau      : float     sigmoid temperature

    Returns
    -------
    V            : (n, T+1)  value function (expected future earnings)
    pi           : (n, n, T) accept probability for each (zone, dest, minute)
    mean_accept  : (n, T)    P_dest-weighted average acceptance rate per zone
    """
    n, T, N = env.n, env.T, env.N

    V            = np.zeros((n, T + 1))
    pi           = np.zeros((n, n, T), dtype=np.float32)
    mean_accept  = np.zeros((n, T))

    # z_prime[z, z'] = z'  — for fancy indexing into V
    z_prime = np.tile(np.arange(n), (n, 1))   # (n, n)

    for t in range(T - 1, -1, -1):
        # Arrival time for each (z, z') pair
        t_arr = np.minimum(t + env.duration_mat, T)   # (n, n)

        # Q-values
        Q_acc = env.fare_mat + V[z_prime, t_arr]   # (n, n)
        Q_rej = V[:, t + 1]                         # (n,)

        # Sigmoid accept probability
        adv  = (Q_acc - Q_rej[:, None]) / tau
        pi_t = 1.0 / (1.0 + np.exp(-np.clip(adv, -500.0, 500.0)))   # (n, n)
        pi[:, :, t] = pi_t

        # P_dest-weighted mean acceptance rate
        mean_accept_t = (pi_t * env.P_dest).sum(axis=1)   # (n,)
        mean_accept[:, t] = mean_accept_t

        # Offer probability: ride pool count / idle driver count
        idle_count = mu_idle[:, t] * N                    # (n,) number of idle drivers
        p_offer = np.where(
            idle_count > 1e-6,
            np.minimum(1.0, R[:, t] / np.maximum(idle_count, 1e-12)),
            0.0,
        )   # (n,)

        # Expected value when offered — averaged over destinations via P_dest
        E_offered = (
            (pi_t * Q_acc * env.P_dest).sum(axis=1)   # accept component
            + Q_rej * (1.0 - mean_accept_t)            # reject component
        )   # (n,)

        # Bellman update
        V[:, t] = p_offer * E_offered + (1.0 - p_offer) * Q_rej

    return V, pi, mean_accept
