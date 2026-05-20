"""
Real environment for Phase 2 MFG.
Loads preprocessed March 11, 2025 TLC parameters.
"""

import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class RideSharingEnvReal:
    """
    Real NYC ride-sharing environment built from March 11, 2025 HVFHV data.

    Key attributes
    --------------
    n            : int          number of TLC zones (259)
    T            : int          time steps = 1440 (minutes in a day)
    N            : int          total estimated drivers
    zone_ids     : (n,)         TLC zone IDs
    X_zt         : (n, T)       ride demand — trips starting at zone z at minute t
    fare_mat     : (n, n)       median driver pay for trips z→z' (dollars)
    duration_mat : (n, n) int   median trip duration z→z' (minutes, ≥1)
    P_dest       : (n, n)       empirical O-D probability P(dest=z'|pickup=z)
    mu0          : (n,)         initial idle fraction ∝ total daily pickups
    """

    def __init__(self, data_dir=DATA_DIR):
        self.X_zt        = np.load(f"{data_dir}/X_zt.npy")           # (n, T)
        self.fare_mat    = np.load(f"{data_dir}/fare_mat.npy")        # (n, n)
        self.duration_mat= np.load(f"{data_dir}/duration_mat.npy").astype(int)  # (n, n)
        self.P_dest      = np.load(f"{data_dir}/P_dest.npy")          # (n, n)
        self.zone_ids    = np.load(f"{data_dir}/zone_ids.npy")        # (n,)

        with open(f"{data_dir}/N.txt") as f:
            self.N = int(f.read().strip())

        self.n = len(self.zone_ids)
        self.T = 1440

        # Initial distribution: proportional to total daily pickups
        daily_pickups = self.X_zt.sum(axis=1)       # (n,)
        self.mu0 = daily_pickups / daily_pickups.sum()  # (n,) sums to 1

    def summary(self):
        print(f"RideSharingEnvReal")
        print(f"  Zones        : {self.n}")
        print(f"  Time steps T : {self.T}")
        print(f"  Total drivers: {self.N:,}")
        print(f"  Total rides  : {self.X_zt.sum():.0f}")
        print(f"  Max X[z,t]   : {self.X_zt.max():.0f} rides/minute")
        print(f"  Fare range   : ${self.fare_mat.min():.2f} – ${self.fare_mat.max():.2f}")
        print(f"  Duration range: {self.duration_mat.min()} – {self.duration_mat.max()} min")
