import numpy as np

G = 7
N_ZONES = 49
T_HORIZON = 500
N_DRIVERS = 500
FARE_RATE = 0.5
X_MAX = 3.0


class RideSharingEnv:
    """
    7×7 grid ride-sharing environment for finite-horizon MFG.

    Drivers accept or reject offered rides; no proactive repositioning.
    A driver's location changes only when they accept a ride.

    State: (zone z, time t) when idle.
    Action: accept or reject the offered ride (if one is offered).
    """

    def __init__(self, demand_profile='hotspot'):
        self.g = G
        self.n = N_ZONES
        self.T = T_HORIZON
        self.N = N_DRIVERS
        self.fare_rate = FARE_RATE
        self.demand_profile = demand_profile

        # Zone coordinates (row-major: z = r*7 + c)
        self.rows = np.arange(N_ZONES) // G   # (n,)
        self.cols = np.arange(N_ZONES) % G    # (n,)

        # Manhattan distance matrix d[z, z'] = |r_z - r_z'| + |c_z - c_z'|  (n, n)
        self.dist = (np.abs(self.rows[:, None] - self.rows[None, :]) +
                     np.abs(self.cols[:, None] - self.cols[None, :]))

        # Fare matrix: fare_rate * distance  (n, n)
        self.fare_mat = FARE_RATE * self.dist

        # Average ride distance from each zone (over all 49 destinations, including self at d=0)
        self.avg_dist = self.dist.mean(axis=1)  # (n,)

        # Demand: X[z] rides per time step; lam[z] = X[z]/N per-driver normalized rate
        self.X = self._make_demand(demand_profile)   # (n,)
        self.lam = self.X / N_DRIVERS                # (n,)

    def _make_demand(self, profile):
        r, c = self.rows, self.cols
        if profile == 'hotspot':
            # Single Gaussian centered at center zone (3,3), σ=2 → denominator 2σ²=8
            G_vals = np.exp(-((r - 3) ** 2 + (c - 3) ** 2) / 8.0)
            return X_MAX * G_vals

        elif profile == 'uniform':
            return np.full(N_ZONES, X_MAX)

        elif profile == 'two_hotspot':
            # Two Gaussians: center (3,3) and upper-right (1,5); divided by 2 to
            # keep total ride supply comparable to the single-hotspot profile
            G1 = np.exp(-((r - 3) ** 2 + (c - 3) ** 2) / 8.0)
            G2 = np.exp(-((r - 1) ** 2 + (c - 5) ** 2) / 8.0)
            return X_MAX * (G1 + G2) / 2.0

        else:
            raise ValueError(f"Unknown demand profile: {profile!r}")
