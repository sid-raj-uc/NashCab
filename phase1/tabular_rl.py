import numpy as np


def backward_induction(env, mu_idle, tau=0.1):
    """
    Finite-horizon backward induction given a fixed mean field mu_idle.

    At each (z, t) the driver is offered a ride to z' ~ Uniform(Z \\ {z}) with
    probability p_offer(z,t).  They accept with sigmoid probability based on
    the Q-value advantage.  Self-rides (z'=z, d=0) are excluded to avoid a
    circular reference in V[z, t].

    Parameters
    ----------
    env       : RideSharingEnv
    mu_idle   : (n, T+1) array  — fraction of drivers idle at zone z at time t
    tau       : float           — softmax temperature (default 0.1)

    Returns
    -------
    V            : (n, T+1)  value function; V[z, T] = 0 by construction
    pi           : (n, n, T) accept probabilities; pi[z, z', t] includes diagonal
                   but diagonal is excluded from all aggregate computations
    mean_accept  : (n, T)    average acceptance rate over non-self destinations
    """
    n = env.n
    T = env.T

    V = np.zeros((n, T + 1))
    pi = np.zeros((n, n, T))
    mean_accept = np.zeros((n, T))

    # Exclude self-rides: mask[z, z'] = True iff z' != z
    mask = ~np.eye(n, dtype=bool)   # (n, n)

    # For fancy indexing: z_prime[z, z'] = z'
    z_prime = np.tile(np.arange(n), (n, 1))   # (n, n)

    for t in range(T - 1, -1, -1):
        # Arrival time for each (z, z') pair, capped at terminal T
        t_arr = np.minimum(t + env.dist, T)    # (n, n), values in [t, T]

        # Q_accept[z, z'] = fare(z, z') + V[z', t_arrive]
        # For z'=z: t_arr[z,z]=t, V[z,t] not yet assigned (=0 initially); masked out below
        Q_acc = env.fare_mat + V[z_prime, t_arr]   # (n, n)

        # Q_reject[z] = V[z, t+1]
        Q_rej = V[:, t + 1]   # (n,)

        # Sigmoid accept probability; clip adv to prevent float overflow in exp
        adv = (Q_acc - Q_rej[:, None]) / tau            # (n, n)
        pi_t = 1.0 / (1.0 + np.exp(-np.clip(adv, -500.0, 500.0)))   # (n, n)
        pi[:, :, t] = pi_t

        # Mean acceptance rate, averaged over n-1 non-self destinations
        mean_accept_t = (pi_t * mask).sum(axis=1) / (n - 1)   # (n,)
        mean_accept[:, t] = mean_accept_t

        # Offer probability: p_offer = min(1, lam / mu_idle)
        # Each idle driver independently receives an offer with this probability.
        # A rejected ride is discarded (memoryless, stable fixed-point structure).
        p_offer = np.where(
            mu_idle[:, t] > 1e-12,
            np.minimum(1.0, env.lam / mu_idle[:, t]),
            1.0,
        )   # (n,)

        # Expected value when a ride is offered:
        #   E[p_acc * Q_acc + (1-p_acc) * Q_rej] over z'~Uniform(Z\{z})
        E_offered = (
            (pi_t * Q_acc * mask).sum(axis=1) / (n - 1)
            + Q_rej * (1.0 - mean_accept_t)
        )   # (n,)

        # Bellman update
        V[:, t] = p_offer * E_offered + (1.0 - p_offer) * Q_rej

    return V, pi, mean_accept
