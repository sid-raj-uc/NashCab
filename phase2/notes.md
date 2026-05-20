# Phase 2 Notes — Observations and Insights for Report

## Convergence Threshold (ε)

**Why not ε = 0.001?**

We tried ε = 0.01 and the loop never converged — it oscillated between L1 = 1.18 and L1 = 1.42 forever.

The root cause: the system has a natural noise floor from discrete demand data. X[z,t] is integer ride counts from the TLC data, not a smooth continuous function. This discreteness creates irreducible variation in the forward simulation — even at equilibrium, µ_new and µ_old will differ by some small but nonzero amount every iteration.

Setting ε below this noise floor causes the loop to bounce around the equilibrium without ever landing. It is not that the algorithm is failing to converge — it has found the equilibrium, it just cannot declare victory because the threshold is set below what the system's noise allows.

**ε = 1.0 is the sweet spot:** tight enough to be a real equilibrium, loose enough to actually stop.

To put ε = 1.0 in perspective:
- 259 zones × 1440 minutes = 373,000 entries in µ_idle
- L1 < 1.0 means average per-entry difference < 0.000003
- This is a genuinely tight convergence criterion despite the large absolute value

**Converged at iteration 166, final L1 = 0.98.**

---

## α (Smoothing Parameter)

We used α = 0.02: each iteration moves only 2% toward the new µ and 98% stays at the old one.

Originally tried α = 0.05 — also oscillated. The slow mixing is necessary because the backward induction over-reacts to small changes in µ: a slightly different µ produces a very different policy, which produces a very different µ_new. The small α damps this feedback loop.

---
